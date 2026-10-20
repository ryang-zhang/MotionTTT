"""
Smoke test for loading the `all_data` mixture via `get_vla_dataset`.

Run from the repo root (so `DiT4DiT.*` imports resolve):
    python -m DiT4DiT.dataloader.test_all_data
"""

from pathlib import Path

from omegaconf import OmegaConf

from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "config/action_pretrain/mixture_action_posttrain.yaml"
)


def _describe(value, depth=0, max_depth=2):
    indent = "  " * depth
    if hasattr(value, "shape"):
        return f"{type(value).__name__}{tuple(value.shape)} dtype={getattr(value, 'dtype', '?')}"
    if isinstance(value, dict):
        if depth >= max_depth:
            return f"dict(keys={list(value.keys())})"
        lines = ["{"]
        for k, v in value.items():
            lines.append(f"{indent}  {k!r}: {_describe(v, depth + 1, max_depth)}")
        lines.append(f"{indent}}}")
        return "\n".join(lines)
    if isinstance(value, (list, tuple)):
        if depth >= max_depth:
            return f"{type(value).__name__}(len={len(value)})"
        head = ", ".join(_describe(v, depth + 1, max_depth) for v in value[:3])
        more = ", ..." if len(value) > 3 else ""
        return f"{type(value).__name__}[len={len(value)}]({head}{more})"
    return repr(value)[:120]


def main():
    cfg = OmegaConf.load(CONFIG_PATH)
    data_cfg = cfg.datasets.vla_data
    assert data_cfg.data_mix == "all_data", (
        f"expected data_mix='all_data' in config, got {data_cfg.data_mix!r}"
    )

    print(f"[config] data_root_dir = {data_cfg.data_root_dir}")
    print(f"[config] data_mix     = {data_cfg.data_mix}")

    dataset = get_vla_dataset(data_cfg=data_cfg)

    print(f"[dataset] type = {type(dataset).__name__}")
    print(f"[dataset] len  = {len(dataset)}")

    sub_datasets = getattr(dataset, "datasets", None)
    if sub_datasets is not None:
        print(f"[dataset] sub-datasets = {len(sub_datasets)}")
        for i, sd in enumerate(sub_datasets):
            name = getattr(sd, "dataset_name", None) or getattr(sd, "_dataset_path", type(sd).__name__)
            try:
                n = len(sd)
            except Exception as e:  # noqa: BLE001
                n = f"<len failed: {e}>"
            print(f"  [{i:02d}] {name}  len={n}")

    print("\n[sample 0]")
    sample = dataset[0]
    print(_describe(sample))


if __name__ == "__main__":
    main()
