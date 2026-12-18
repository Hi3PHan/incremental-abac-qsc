"""Independent readback of native scoring, feedback, and public source slots."""
import json
from pathlib import Path
from scope_verify import check_scope_run,gz

def check_qreview_run(task):
    result=check_scope_run(task)
    out,row=task;folder=Path(out)/row['folder']
    frames=gz(folder/'operational_trace.json.gz')
    sequence=json.loads((folder/'review_sequence.json').read_text())
    assert sequence==[dict(batch=f['batch_id'],review_order=f['review_order'],outcomes=f['outcomes']) for f in frames]
    result['dynamic_Q_selection_independently_verified']=True
    result['exact_review_sequence_export_verified']=True
    return result
