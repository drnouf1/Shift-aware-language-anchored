"""Run only the frozen-proposal detection feature stage."""
import sys
sys.path.insert(0, '/home/claude/work/scripts')
import extract as E
E.stage_det()
print('det done', flush=True)
