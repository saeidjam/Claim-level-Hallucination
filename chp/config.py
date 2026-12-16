import copy
import yaml


def deep_update(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_path(cfg, dotted, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        set_path(cfg, key, value)
    return cfg


def agents_for(cfg, n):
    base = cfg["agents"]
    roles = ["primary", "independent", "evidence", "critic", "consistency", "validator"]
    out = []
    for i in range(n):
        a = dict(base[i % len(base)])
        a["id"] = f"A{i + 1}"
        a["role"] = roles[i % len(roles)]
        out.append(a)
    return out
