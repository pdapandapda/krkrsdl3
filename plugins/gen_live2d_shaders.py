#!/usr/bin/env python3
"""Generate plugins/live2d_shaders_inc.h from Cubism SDK StandardES shaders.

Usage: python3 gen_live2d_shaders.py [sdk_framework_dir]
Default SDK path: plugins/cubism/Framework
The generated header is git-ignored (contains Live2D SDK shader sources).
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
framework = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'cubism', 'Framework')
src = os.path.join(framework, 'Rendering', 'OpenGL', 'Shaders', 'StandardES')
out = os.path.join(HERE, 'live2d_shaders_inc.h')

files = sorted(glob.glob(os.path.join(src, '*.frag')) + glob.glob(os.path.join(src, '*.vert')))
if not files:
    sys.exit('no shaders found in ' + src)

with open(out, 'w', encoding='utf-8') as f:
    f.write('// Auto-generated from Cubism SDK StandardES shaders. Do not edit.\n')
    f.write('#pragma once\n#include <unordered_map>\n#include <string>\n')
    f.write('static const std::unordered_map<std::string, std::string> kLive2DShaderSources = {\n')
    for p in files:
        name = os.path.basename(p)
        text = open(p, encoding='utf-8-sig').read()
        if ')L2D"' in text or 'L2D"' in text:
            sys.exit('raw string delimiter conflict in ' + p)
        f.write('    {"%s", R"L2D(%s)L2D"},\n' % (name, text))
    f.write('};\n')
print('%d shaders -> %s (%d bytes)' % (len(files), out, os.path.getsize(out)))
