"""Read BVH timing and hierarchy without assuming a fixed dataset frame rate."""
import re
from pathlib import Path


def metadata(path):
    names, parents, stack = [], [], []
    pending = None
    motion = False
    frames = frame_time = None
    with Path(path).open() as stream:
        for line in stream:
            line = line.strip()
            if line == 'MOTION':
                motion = True
                continue
            if not motion:
                # Tokenize braces as well as words to support same-line braces.
                tokens = re.findall(r'[^\s{}]+|[{}]', line)
                i = 0
                while i < len(tokens):
                    token = tokens[i]
                    if token in ('ROOT', 'JOINT'):
                        i += 1
                        if i >= len(tokens) or pending is not None:
                            raise ValueError('Invalid BVH hierarchy')
                        pending = len(names)
                        names.append(tokens[i])
                        parents.append(stack[-1] if stack else -1)
                    elif token == 'End':
                        if i+1 >= len(tokens) or tokens[i+1] != 'Site':
                            raise ValueError('Invalid End Site')
                        i += 1
                        pending = -2
                    elif token == '{':
                        if pending is None:
                            raise ValueError('Unexpected BVH brace')
                        stack.append(pending)
                        pending = None
                    elif token == '}':
                        if not stack:
                            raise ValueError('Unbalanced BVH hierarchy')
                        stack.pop()
                    i += 1
            elif line.startswith('Frames:'):
                frames = int(line.split(':', 1)[1])
            elif line.startswith('Frame Time:'):
                frame_time = float(line.split(':', 1)[1])
                break
    if not motion or stack or pending is not None or not names or len(set(names)) != len(names) or parents.count(-1) != 1:
        raise ValueError('Invalid BVH skeleton')
    if frames is None or frames < 2 or frame_time is None or not 0 < frame_time < 1:
        raise ValueError('Invalid BVH frame metadata')
    return dict(names=names, parents=parents, frames=frames, fps=1/frame_time)
