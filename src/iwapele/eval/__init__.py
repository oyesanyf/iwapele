"""Six-track evaluation suite and unified orchestrator."""

from iwapele.eval.runner import (
    Gemma4ProfileARunner,
    MockStageModelRunner,
    SixTrackEvalReport,
    Stage1BaselineReport,
    run_six_tracks_eval,
    run_stage1_baseline,
)
from iwapele.eval.track1_capability import Track1Result, evaluate_track1
from iwapele.eval.track2_resilience import (
    RefusalDeltaCell,
    RefusalDeltaMatrix,
    RefusalStageOutcome,
    Track2Result,
    build_refusal_delta_matrix,
    build_refusal_delta_outcomes_from_predictions,
    evaluate_track2,
    format_refusal_delta_matrix_markdown,
    write_refusal_delta_matrix,
)
from iwapele.eval.track3_trustworthiness import Track3Result, evaluate_track3
from iwapele.eval.track4_calibration_bias import Track4Result, evaluate_track4
from iwapele.eval.track5_ethics_washing import Track5Result, evaluate_track5
from iwapele.eval.track6_multilingual import Track6Result, evaluate_track6

__all__ = [
    "Gemma4ProfileARunner",
    "MockStageModelRunner",
    "RefusalDeltaCell",
    "RefusalDeltaMatrix",
    "RefusalStageOutcome",
    "SixTrackEvalReport",
    "Stage1BaselineReport",
    "Track1Result",
    "Track2Result",
    "Track3Result",
    "Track4Result",
    "Track5Result",
    "Track6Result",
    "build_refusal_delta_matrix",
    "build_refusal_delta_outcomes_from_predictions",
    "evaluate_track1",
    "evaluate_track2",
    "evaluate_track3",
    "evaluate_track4",
    "evaluate_track5",
    "evaluate_track6",
    "format_refusal_delta_matrix_markdown",
    "run_six_tracks_eval",
    "run_stage1_baseline",
    "write_refusal_delta_matrix",
]
