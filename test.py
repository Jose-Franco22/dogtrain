import mujoco

from mujoco.viewer import launch

# Load the MuJoCo model
model = mujoco.MjModel.from_xml_path("dogfeo.xml")  # Ensure your XML file name matches
data = mujoco.MjData(model)

# Simulation duration


# Launch the viewer
with launch(model, data) as viewer:
    print("")
