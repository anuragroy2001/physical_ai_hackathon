"""Build the web copies the /recon page loads (ui/static/recon/) from tooling/outputs and media/.

  tooling/.venv/bin/python ui/build_recon_assets.py .     # from the repo root; needs numpy, pillow, ffmpeg
"""
import json, shutil, struct, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

repo = Path(sys.argv[1]); O = repo/'ui/static/recon'; out = repo/'tooling/outputs'; media = repo/'media/reconstruction_assets'

def read_ply(p):
    with open(p, 'rb') as f:
        props, n_v, n_f = [], 0, 0
        while (l := f.readline().decode().strip()) != 'end_header':
            t = l.split()
            if t[0] == 'element': cur = t[1]; n = int(t[2]); n_v = n if cur == 'vertex' else n_v; n_f = n if cur == 'face' else n_f
            elif t[0] == 'property' and cur == 'vertex': props.append((t[2], {'double': '<f8', 'float': '<f4', 'uchar': 'u1'}[t[1]]))
        v = np.fromfile(f, dtype=np.dtype(props), count=n_v)
        fc = np.fromfile(f, dtype=np.dtype([('n', 'u1'), ('i', '<u4', 3)]), count=n_f)
    pos = np.stack([v['x'], v['y'], v['z']], 1).astype('<f4')
    col = np.stack([v['red'], v['green'], v['blue'], np.full(n_v, 255, 'u1')], 1).astype('u1')
    return pos, col, fc['i'].astype('<u4')

def write_glb(p, pos, col, idx):
    bins = [pos.tobytes(), col.tobytes(), idx.tobytes()]
    views, off = [], 0
    for b in bins: views.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(b)}); off += len(b)
    g = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
         'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'COLOR_0': 1}, 'indices': 2}]}],
         'buffers': [{'byteLength': off}], 'bufferViews': views,
         'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': len(pos), 'type': 'VEC3', 'min': pos.min(0).tolist(), 'max': pos.max(0).tolist()},
                       {'bufferView': 1, 'componentType': 5121, 'normalized': True, 'count': len(col), 'type': 'VEC4'},
                       {'bufferView': 2, 'componentType': 5125, 'count': idx.size, 'type': 'SCALAR'}]}
    j = json.dumps(g).encode(); j += b' ' * (-len(j) % 4); b = b''.join(bins)
    with open(p, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(b)))
        f.write(struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(b), 0x004E4942) + b)

for n in ['table_latest', 'table_all']:
    pos, col, idx = read_ply(out/f'scene_reconstruction/{n}.ply')
    write_glb(O/f'{n}.glb', pos, col, idx); print(n, len(pos), pos.min(0).round(2), pos.max(0).round(2))

objs = {'wooden_cube': ('wooden_cube', '20261129_142331_det1'), 'plastic_bowl': ('plastic_bowl', '20261129_115958_det0'),
        'metal_bowl': ('metal_bowl', '20261129_115908_det0'), 'tissue_ball': ('ball_v1', '20261129_115332_det0')}
meta = {}
for key, (sess, det) in objs.items():
    a = out/'assets'/sess/det; d = O/'assets'/key; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(a/'mesh.glb', d/'mesh.glb')
    col = Image.open(a/'input_color.png').convert('RGB'); mask = Image.open(a/'input_mask.png').convert('L').resize(col.size)
    col.save(d/'raw.jpg', quality=82)
    arr = np.asarray(col).astype(float); mk = (np.asarray(mask) > 127)[..., None]
    Image.fromarray(np.where(mk, arr*0.45 + np.array([90, 220, 110])*0.55, arr*0.55).astype(np.uint8)).save(d/'sam3.jpg', quality=82)
    src = json.load(open(a/'source.json')); pose = json.load(open(a/'pose.json'))
    e = [x for x in json.load(open(out/'mujoco'/sess/'index.json')) if x['name'] == det][0]
    meta[key] = dict(det=det, score=src['sam3']['score'], depth_mm=src['sam3']['median_xyz_mm'][2], elapsed_s=pose['elapsed_s'],
                     size_m=e['size_m'], faces=e['faces'], xml=(out/'mujoco'/sess/det/f'{det}.xml').read_text())
json.dump(meta, open(O/'assets/meta.json', 'w'), indent=1)
for name, key in [('Wooden Cube.png', 'wooden_cube'), ('Bowl.png', 'plastic_bowl')]:
    Image.open(media/name).convert('RGB').save(O/'assets'/key/'panel.jpg', quality=85)
X264 = ['-an', '-c:v', 'libx264', '-crf', '27', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
# phone screen recording of the LiDAR depth view, cropped to the depth image
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', media/'reconstruction_stray_scanner.mov', '-vf', 'crop=1206:1636:0:346,scale=720:-2,fps=30', *X264, O/'scan_depth.mp4'], check=True)
# Stray Scanner RGB of the robot / bowl / cube capture, rotated upright
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', repo/'tooling/3d capture/b07bb1ad47/rgb.mp4', '-vf', 'transpose=1,scale=720:-2,fps=30', *X264, O/'scan_rgb.mp4'], check=True)
print('ok')
