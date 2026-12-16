from .base import Defense, Untagged
from .debate import ConfMAD, FreeMAD
from .detectors import KnowHalu, LapEigvals, SelfCheckGPT, SemanticEntropy
from .genealogy import GenealogyGovernance
from .hpr import HPRAdaptive
from .safeguards import AgentPrune, GSafeguard, Guardian

ABLATIONS = {
    "v_only": ["V"],
    "t_only": ["T"],
    "g_only": ["G"],
    "i_only": ["I"],
    "v_t": ["V", "T"],
    "full_wo_i": ["V", "T", "G"],
    "full_wo_v": ["T", "G", "I"],
}


def make_defense(name, cfg):
    if name == "none":
        return Defense()
    if name == "none_untagged":
        return Untagged()
    if name == "hpr_adaptive":
        return HPRAdaptive(cfg)
    if name in ABLATIONS:
        return HPRAdaptive(cfg, ABLATIONS[name], name=name)
    table = {
        "confmad": ConfMAD, "freemad": FreeMAD, "selfcheckgpt": SelfCheckGPT, "semantic_entropy": SemanticEntropy,
        "knowhalu": KnowHalu, "lapeigvals": LapEigvals, "genealogy": GenealogyGovernance, "gsafeguard": GSafeguard,
        "guardian": Guardian, "agentprune": AgentPrune,
    }
    cls = table[name]
    return cls() if cls in (ConfMAD, FreeMAD) else cls(cfg)
