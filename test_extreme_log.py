import json
import yaml
from pathlib import Path

from src.incremental.candidates import CandidateConfig
from src.incremental.evolution import EvolutionConfig, EvolutionScenario
from src.incremental.pipeline import IncrementalExperiment, PipelineConfig
from src.incremental.triage import TriageConfig

def test_extreme():
    base = yaml.safe_load(Path("experiments/incremental_ewm_ahp.yaml").read_text(encoding="utf-8"))
    
    # Increase batches and requests drastically
    evolution_raw = dict(base["evolution"])
    evolution_raw["seed"] = 42
    evolution_raw["total_batches"] = 50 
    evolution_raw["requests_per_batch"] = 240
    evolution = EvolutionConfig(**evolution_raw)
    
    mode = "ewm_ahp"
    triage_raw = dict(base["triage"])
    triage_raw["weighting_mode"] = mode
    candidate_raw = dict(base["candidate"])
    candidate_raw["scoring_mode"] = mode
    
    root = Path(__file__).resolve().parent
    registry = json.loads((root / 'datasets/benchmark_sources/registry.json').read_text())
    entry = next(e for e in registry['datasets'] if e['id'] == 'abac_lab_edocument')
    scenario = EvolutionScenario.from_abac_file(
        str(root / entry['path']),
        evolution,
        holdout_count=2,
        holdout_strategy="diverse",
        allow_constrained_holdout=False,
    )
    
    pipeline = PipelineConfig(
        triage=TriageConfig(**triage_raw),
        candidate=CandidateConfig(**candidate_raw),
        biclique_min_support=2,
        review_top_k=10,
        semantic_subsumption=True,
    )
    
    print("Running extreme log experiment on eDocument (diverse holdout)...")
    result = IncrementalExperiment(scenario, pipeline).run()
    
    print(f"Recovery Rate: {result.summary.get('heldout_recovery_rate')}")
    print(f"Recovered Count: {result.summary.get('recovered_heldout_count')}")
    print(f"Total Promoted: {result.summary.get('triage_promoted_count')}")

if __name__ == "__main__":
    test_extreme()
