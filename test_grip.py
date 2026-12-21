import json
from pathlib import Path
import hardware_bridge as hb

cal = json.loads((Path(hb.DEFAULT_CALIB_DIR) / f"{hb.DEFAULT_ID}.json").read_text())
print(cal["wrist_flex"])      # range_min / range_max / homing_offset