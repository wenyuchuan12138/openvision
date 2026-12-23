"""Self-contained Route 2.5 MM-Grounding-DINO Neural-HMM + s1-POMDP package."""
from pathlib import Path

from src.mm_hmm.extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.mm_hmm.neural_hmm import NeuralHMMOutput, NeuralLatentHMMDecoder
from src.mm_hmm.pomdp_detector import NeuralHMMPOMDPDetector, select_hmm_s1_macro_rois
from src.mm_hmm.wbf import ActiveWBFResult, ViewDetection, cross_view_bayesian_wbf

DEFAULT_MM_GROUNDING_DINO_ID = "openmmlab-community/mm_grounding_dino_base_all"
FALLBACK_MM_GROUNDING_DINO_ID = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det"
DEFAULT_HMM_WEIGHTS_PATH = Path(__file__).resolve().with_name("best_neural_hmm.pt")

__all__ = [
    "ActiveWBFResult",
    "DEFAULT_HMM_WEIGHTS_PATH",
    "DEFAULT_MM_GROUNDING_DINO_ID",
    "DecoderTrajectory",
    "LLMDetBackboneExtractor",
    "NeuralHMMOutput",
    "NeuralHMMPOMDPDetector",
    "NeuralLatentHMMDecoder",
    "ViewDetection",
    "cross_view_bayesian_wbf",
    "select_hmm_s1_macro_rois",
]
