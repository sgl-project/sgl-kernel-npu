#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/hcomm_channel.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <deep_jit/backend/ascend/driver.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>

#define DG_HCOMM_CHECK(cmd)                                                           \
    do {                                                                              \
        const auto dg_hcomm_status = (cmd);                                           \
        DJ_HOST_ASSERT(static_cast<int>(dg_hcomm_status) == 0, "{} failed: {}", #cmd, \
                       static_cast<int>(dg_hcomm_status));                            \
    } while (0)

namespace deep_gemm {

// UBC_CTP queues over a separate registration of the MegaMoE allocation
struct UrmaChannels {
    std::array<EndpointHandle, urma::kCombineNumLanes> endpoints{};
    std::array<HcommMemHandle, urma::kCombineNumLanes> memories{};
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    const std::vector<uint32_t> rank_hosts;
    void *device_channels = nullptr;

    UrmaChannels(HcclComm comm, void *buffer, uint64_t num_bytes, uint32_t rank_idx, uint32_t num_ranks,
                 uint32_t num_jetties, const std::string &buffer_name, const std::vector<uint32_t> &rank_hosts)
        : rank_hosts(rank_hosts)
    {
        if (num_ranks == 1) return;

        std::vector<uint32_t> rank_slots(num_ranks);
        uint32_t ranks_per_host = 0;
        if (not rank_hosts.empty()) {
            DJ_HOST_ASSERT(rank_hosts.size() == num_ranks, "Expected {} Combine URMA host IDs", num_ranks);
            std::map<uint32_t, std::vector<uint32_t>> hosts;
            for (uint32_t rank = 0; rank < num_ranks; ++rank)
                hosts[rank_hosts[rank]].push_back(rank);
            DJ_HOST_ASSERT(hosts.size() > 1, "Combine URMA host IDs must describe at least two hosts");
            ranks_per_host = static_cast<uint32_t>(hosts.begin()->second.size());
            DJ_HOST_ASSERT((ranks_per_host & (ranks_per_host - 1)) == 0);
            uint32_t slot = 0;
            for (const auto &[host, ranks] : hosts) {
                DJ_HOST_ASSERT(ranks.size() == ranks_per_host, "Combine URMA host {} has {} ranks, expected {}", host,
                               ranks.size(), ranks_per_host);
                for (const auto rank : ranks)
                    rank_slots[rank] = slot++;
            }
        }
        uint32_t *layers = nullptr;
        uint32_t num_layers = 0;
        DG_HCOMM_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
        DJ_HOST_ASSERT(num_layers >= 2);
        const auto layer = layers[1];
        const uint32_t num_lanes = urma::combine_num_lanes(num_ranks);
        std::array<std::vector<CommLink>, urma::kCombineNumLanes> peers;
        std::vector<uint32_t> peer_ranks;
        for (uint32_t peer_idx = 0; peer_idx < num_ranks; ++peer_idx) {
            if (peer_idx == rank_idx or (not rank_hosts.empty() and rank_hosts[peer_idx] == rank_hosts[rank_idx]))
                continue;
            CommLink *links = nullptr;
            uint32_t num_links = 0;
            DG_HCOMM_CHECK(HcclRankGraphGetLinks(comm, layer, rank_idx, peer_idx, &links, &num_links));
            for (uint32_t lane = 0; lane < num_lanes; ++lane) {
                uint32_t link_idx = 0;
                for (; link_idx < num_links; ++link_idx) {
                    if (links[link_idx].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP) continue;
                    if (num_lanes == 1) break;
                    EndpointAttrBwCoeff width = 0;
                    DG_HCOMM_CHECK(HcclRankGraphGetEndpointInfo(comm, rank_idx, &links[link_idx].srcEndpointDesc,
                                                                ENDPOINT_ATTR_BW_COEFF, sizeof(width), &width));
                    if (width == (lane == 0 ? 6 : 2)) break;
                }
                DJ_HOST_ASSERT(link_idx < num_links, "No UBC_CTP link to rank {} for lane {}", peer_idx, lane);
                peers[lane].push_back(links[link_idx]);
            }
            peer_ranks.push_back(peer_idx);
        }
        DJ_HOST_ASSERT(not peer_ranks.empty(), "Rank {} has no Combine CTP peers", rank_idx);
        struct Bootstrap {
            EndpointDesc descriptor{};
            uint32_t port = 0;
        };
        std::vector<Bootstrap> local(num_lanes), remote;
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            const auto &descriptor = peers[lane].front().srcEndpointDesc;
            for (const auto &peer : peers[lane]) {
                DJ_HOST_ASSERT(
                    peer.srcEndpointDesc.protocol == descriptor.protocol and
                    peer.srcEndpointDesc.commAddr.type == descriptor.commAddr.type and
                    std::memcmp(peer.srcEndpointDesc.commAddr.raws, descriptor.commAddr.raws,
                                sizeof(descriptor.commAddr.raws)) == 0 and
                    peer.srcEndpointDesc.loc.locType == descriptor.loc.locType and
                    std::memcmp(peer.srcEndpointDesc.loc.raws, descriptor.loc.raws, sizeof(descriptor.loc.raws)) == 0);
            }
            local[lane].descriptor = descriptor;
            DG_HCOMM_CHECK(HcommEndpointCreate(&descriptor, &endpoints[lane]));
            CommMem region{};
            region.type = COMM_MEM_TYPE_DEVICE;
            region.addr = buffer;
            region.size = num_bytes;
            DG_HCOMM_CHECK(HcommMemReg(endpoints[lane], buffer_name.c_str(), &region, &memories[lane]));
            DG_HCOMM_CHECK(HcommEndpointGetListenPort(endpoints[lane], &local[lane].port));
            DJ_HOST_ASSERT(local[lane].port > 0 and local[lane].port <= UINT16_MAX);
        }

        std::vector<uint16_t> ports(num_ranks);
        if (num_lanes == 1) {
            // Preserve the original single-endpoint bootstrap for EP8/EP16.
            void *device_ports = nullptr;
            const size_t num_port_bytes = num_ranks * sizeof(uint16_t);
            DJ_ACL_CHECK(aclrtMalloc(&device_ports, num_port_bytes + sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY));
            auto local_port = static_cast<uint8_t *>(device_ports) + num_port_bytes;
            const auto port_value = static_cast<uint16_t>(local[0].port);
            DJ_ACL_CHECK(aclrtMemcpy(local_port, sizeof(port_value), &port_value, sizeof(port_value),
                                     ACL_MEMCPY_HOST_TO_DEVICE));
            const auto stream = c10_npu::getCurrentNPUStream();
            DG_HCOMM_CHECK(HcclAllGather(local_port, device_ports, 1, HCCL_DATA_TYPE_UINT16, comm, stream));
            DJ_ACL_CHECK(aclrtSynchronizeStream(stream));
            DJ_ACL_CHECK(
                aclrtMemcpy(ports.data(), num_port_bytes, device_ports, num_port_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            DJ_ACL_CHECK(aclrtFree(device_ports));
        } else {
            // Exchange each rank's locally selected endpoint; do not infer remote width.
            const size_t local_bytes = local.size() * sizeof(Bootstrap);
            const size_t remote_bytes = num_ranks * local_bytes;
            void *device_bootstrap = nullptr;
            DJ_ACL_CHECK(aclrtMalloc(&device_bootstrap, remote_bytes + local_bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
            const auto send = static_cast<uint8_t *>(device_bootstrap) + remote_bytes;
            DJ_ACL_CHECK(aclrtMemcpy(send, local_bytes, local.data(), local_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
            const auto stream = c10_npu::getCurrentNPUStream();
            DG_HCOMM_CHECK(HcclAllGather(send, device_bootstrap, local_bytes, HCCL_DATA_TYPE_UINT8, comm, stream));
            DJ_ACL_CHECK(aclrtSynchronizeStream(stream));
            remote.resize(num_ranks * num_lanes);
            DJ_ACL_CHECK(
                aclrtMemcpy(remote.data(), remote_bytes, device_bootstrap, remote_bytes, ACL_MEMCPY_DEVICE_TO_HOST));
            DJ_ACL_CHECK(aclrtFree(device_bootstrap));
        }

        const uint32_t num_peers = peer_ranks.size();
        const uint32_t num_channels = std::max(num_jetties, num_peers);
        // Paired peers must create matching channels; avoid allocating an unused full group
        const uint32_t num_extra_channels = num_channels % num_peers;
        DJ_HOST_ASSERT(num_ranks % 2 == 0 or num_extra_channels % 2 == 0);
        const uint32_t num_groups = (num_channels + num_peers - 1) / num_peers;
        names.resize(num_lanes * num_channels);
        channels.resize(num_lanes * num_channels);
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            std::vector<HcommChannelDesc> descs(num_channels);
            DG_HCOMM_CHECK(HcommChannelDescInit(descs.data(), num_channels));
            uint32_t channel_idx = 0;
            for (uint32_t group_idx = 0; group_idx < num_groups; ++group_idx) {
                for (uint32_t peer_slot = 0; peer_slot < num_peers; ++peer_slot) {
                    const uint32_t peer_idx = peer_ranks[peer_slot];
                    if (group_idx + 1 == num_groups and num_extra_channels != 0) {
                        if (rank_hosts.empty()) {
                            const uint32_t distance = (peer_idx + num_ranks - rank_idx) % num_ranks;
                            if (std::min(distance, num_ranks - distance) > num_extra_channels / 2 and
                                not(num_extra_channels % 2 != 0 and distance == num_ranks / 2))
                                continue;
                        } else {
                            // 按 host 排成等长块，跨机 XOR 从 ranks_per_host 开始，两端选择一致。
                            const uint32_t peer_delta = rank_slots[rank_idx] ^ rank_slots[peer_idx];
                            if (peer_delta >= ranks_per_host + num_extra_channels) continue;
                        }
                    }
                    auto &name = names[lane * num_channels + channel_idx];
                    name = buffer_name + "/" + std::to_string(std::min(rank_idx, peer_idx)) + "-" +
                           std::to_string(std::max(rank_idx, peer_idx)) + "/" + std::to_string(group_idx);
                    if (num_lanes > 1) name += "/lane" + std::to_string(lane);
                    DJ_HOST_ASSERT(name.size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
                    auto &desc = descs[channel_idx];
                    desc.remoteEndpoint = num_lanes == 1 ? peers[0][peer_slot].dstEndpointDesc
                                                         : remote[peer_idx * num_lanes + lane].descriptor;
                    desc.notifyNum = 3;
                    desc.memHandles = &memories[lane];
                    desc.memHandleNum = 1;
                    desc.role = rank_idx < peer_idx ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                    desc.port = num_lanes == 1 ? ports[std::min(rank_idx, peer_idx)]
                                               : (rank_idx < peer_idx ? local[lane].port
                                                                      : remote[peer_idx * num_lanes + lane].port);
                    desc.channelName = name.c_str();
                    ++channel_idx;
                }
            }
            DJ_HOST_ASSERT(channel_idx == num_channels);
            DG_HCOMM_CHECK(HcommChannelCreate(endpoints[lane], COMM_ENGINE_AIV, descs.data(), num_channels,
                                              channels.data() + lane * num_channels));
        }
        const uint32_t total_channels = num_lanes * num_channels;
        std::vector<int32_t> statuses(total_channels, 1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        while (true) {
            const auto result = HcommChannelGetStatus(channels.data(), total_channels, statuses.data());
            if (result != HCCL_E_AGAIN) DG_HCOMM_CHECK(result);
            if (result == 0) {
                bool ready = true;
                for (auto status : statuses) {
                    DJ_HOST_ASSERT(status == 0 or status == 1, "URMA channel status {}", status);
                    ready &= status == 0;
                }
                if (ready) break;
            }
            DJ_HOST_ASSERT(std::chrono::steady_clock::now() < deadline, "URMA channels did not connect");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
        // Each lane retains the original owner SQ table followed by the peer table.
        std::vector<ChannelHandle> table(num_lanes * (num_jetties + num_ranks));
        for (uint32_t lane = 0; lane < num_lanes; ++lane) {
            const auto lane_channels = channels.begin() + lane * num_channels;
            const auto lane_table = table.begin() + urma::combine_lane_table_offset(lane, num_jetties, num_ranks);
            std::copy_n(lane_channels, num_jetties, lane_table);
            std::set<ChannelHandle> owner_channels(lane_table, lane_table + num_jetties);
            DJ_HOST_ASSERT(owner_channels.size() == num_jetties and owner_channels.count(ChannelHandle{}) == 0,
                           "Rank {} assigned invalid or duplicate Combine SQ owner channels", rank_idx);
            for (uint32_t peer_slot = 0; peer_slot < num_peers; ++peer_slot) {
                DJ_HOST_ASSERT(lane_channels[peer_slot] != ChannelHandle{}, "Rank {} has a null CTP channel to rank {}",
                               rank_idx, peer_ranks[peer_slot]);
                lane_table[num_jetties + peer_ranks[peer_slot]] = lane_channels[peer_slot];
            }
        }
        const size_t num_table_bytes = table.size() * sizeof(ChannelHandle);
        DJ_ACL_CHECK(aclrtMalloc(&device_channels, num_table_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(
            aclrtMemcpy(device_channels, num_table_bytes, table.data(), num_table_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    ~UrmaChannels()
    {
        if (device_channels != nullptr) aclrtFree(device_channels);
        if (not channels.empty()) HcommChannelDestroy(channels.data(), channels.size());
        for (uint32_t lane = 0; lane < urma::kCombineNumLanes; ++lane) {
            if (memories[lane] != nullptr) HcommMemUnreg(endpoints[lane], memories[lane]);
            if (endpoints[lane] != nullptr) HcommEndpointDestroy(endpoints[lane]);
        }
    }
};

}  // namespace deep_gemm
