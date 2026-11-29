"""Open the folio robot in the MuJoCo viewer. Works from any working directory."""
from pathlib import Path

import mujoco
import mujoco.viewer

XML = Path(__file__).resolve().parent / "folio.xml"

print(f"Loading {XML}")
model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
mujoco.viewer.launch(model, data)
