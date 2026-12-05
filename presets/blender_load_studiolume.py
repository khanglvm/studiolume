"""
Blender 4.x / 5.x World HDRI Loader for StudioLume .hdr Studio Domes.
Run inside Blender's Scripting workspace or via:
  blender --background --python blender_load_studiolume.py -- /path/to/01-obsidian-rim-4k.hdr
"""

import sys
import bpy


def load_studiolume_hdri(hdr_path: str, strength: float = 1.0, rotation_z_deg: float = 0.0):
    scene = bpy.context.scene
    if not scene.world:
        scene.world = bpy.data.worlds.new("StudioLumeWorld")
    world = scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = rotation_z_deg * 3.14159265 / 180.0

    env_tex = nodes.new("ShaderNodeTexEnvironment")
    env_tex.image = bpy.data.images.load(hdr_path, check_existing=True)

    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength

    out = nodes.new("ShaderNodeOutputWorld")

    links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
    links.new(env_tex.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    scene.view_settings.view_transform = "AgX"
    print(f"[StudioLume] Loaded {hdr_path} (strength={strength}, rotZ={rotation_z_deg}deg)")


if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1:]
        if args:
            load_studiolume_hdri(args[0])
