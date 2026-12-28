import torch, torch_npu
from sgl_kernel_npu.operators.attention.prepare_hif8_qsmla import prepare_hif8_qsmla

def test_fixed_width_qsmla():
    torch.manual_seed(428)
    count=0
    for batch in (1,8,16):
        for width in (1,4):
            rows=batch*width
            empty=torch.empty((rows,1,1),device='npu',dtype=torch.bool)
            def dst(n):
                return torch.full((n,),-42,dtype=torch.int32,device='npu')
            cu,used,lengths=dst(batch+1),dst(batch),dst(rows).view(rows,1)
            for live in (batch,max(batch-1,0),0,batch):
                for size in (0,1,2047,2048,2049,2050,2051):
                    ids=torch.randint(0,131072,(rows,1,2051),dtype=torch.int32)
                    ids[:,:,size:]=-1
                    if size==2049:
                        ids[:,0,5]=-1
                    ends=torch.arange(1,batch+1,dtype=torch.int64).clamp(max=live)*width
                    prepare_hif8_qsmla(ids.npu(),ends.npu(),cu,used,lengths,empty)
                    ref=(ids>=0).sum(-1,dtype=torch.int32)
                    ref[live*width:]=0
                    assert torch.equal(lengths.cpu(),ref),(batch,width,live,size,lengths.cpu(),ref)
                    assert torch.equal(empty.cpu(),(ref==0).unsqueeze(-1))
                    assert torch.equal(cu.cpu(),torch.arange(batch+1)*width)
                    assert torch.equal(used.cpu(),torch.diff(ends,prepend=torch.zeros(1,dtype=ends.dtype)))
                    count+=1
            print(batch,width,'PASS',count)
    print('ALL PASS',count)
if __name__=='__main__':
    test_fixed_width_qsmla()
