import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("src/env/mjx_single_cube.xml")   # or from_xml_string(xml)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as v:
    while v.is_running():
        mujoco.mj_step(model, data)
        v.sync()
