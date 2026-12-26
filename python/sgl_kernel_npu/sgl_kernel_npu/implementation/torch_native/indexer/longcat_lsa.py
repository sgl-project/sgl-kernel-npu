import torch


def longcat_lsa(query, key, weights, pages, lengths, width):
    result = pages.new_full((len(query), 2048), -1)
    for i, length in enumerate(lengths.tolist()):
        for j in range(width):
            end = max(0, length - width + j + 1)
            row = i * width + j
            if end <= 1040:
                result[row, :end] = torch.arange(end, device=query.device)
                continue
            start = end - 1024
            middle = torch.arange(16, start, device=query.device)
            k = key[pages[i, middle // 128].long(), middle % 128, 0]
            scores = (k.float() @ query[row].float().T).relu() @ weights[row].float()
            chosen = middle[scores.topk(min(1008, len(middle))).indices]
            result[row, :16] = torch.arange(16, device=query.device)
            result[row, 16:1040] = torch.arange(start, end, device=query.device)
            result[row, 1040 : 1040 + len(chosen)] = chosen
    return result
