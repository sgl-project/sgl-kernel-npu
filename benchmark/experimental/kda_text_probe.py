"""Generate one deterministic repeated Chinese prompt for layer and service replay."""
import argparse
import json
from pathlib import Path

# Only Han characters and punctuation. No chat template or special tokens.
TEXT = ("实验室记录了三组长序列的解码时间。第一组保留全部状态，第二组压缩状态，第三组额外保存舍入残差。"
        "如果缓存里有多个请求，并且每次回放都要更新卷积历史，怎样设计对照实验才能区分计算误差和缓存错误？"
        "请先列出需要保持相同的条件，再说明如何测量每个请求的首字延迟和稳定生成速度。")


def encode(root, text):
    if (root / "tiktoken.model").exists():
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        # Restrict the pre-tokenizer to the two classes used above.
        enc = tiktoken.Encoding("han-probe", pat_str=r"\p{Han}+|[，。？]+",
                                mergeable_ranks=load_tiktoken_bpe(str(root / "tiktoken.model")),
                                special_tokens={})
        return enc.encode_ordinary(text)
    from tokenizers import Tokenizer
    enc = Tokenizer.from_file(str(root / "tokenizer.json"))
    return enc.encode(text, add_special_tokens=False).ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=4096)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    ids = encode(args.root, TEXT)
    print(json.dumps([(ids * ((args.count + len(ids) - 1) // len(ids)))[:args.count]]))
