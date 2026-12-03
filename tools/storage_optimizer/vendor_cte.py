"""vendor_cte.py <source folder> -- copy cube_text_encoder.py and the modules it imports from that folder (and
theirs, recursively) into .\\vendor, so the optimizer runs from the harness folder alone. Reads the source folder
only; writes only .\\vendor. Prints each file's sha256. Exit 0 ok, 3 error."""
import ast, hashlib, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, 'vendor')


def local_imports(path, src):
    names = set()
    for node in ast.walk(ast.parse(open(path, encoding='utf-8').read())):
        if isinstance(node, ast.Import):
            names |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split('.')[0])
    return {n for n in names if os.path.isfile(os.path.join(src, n + '.py'))}


def main():
    if len(sys.argv) != 2 or not os.path.isfile(os.path.join(sys.argv[1], 'cube_text_encoder.py')):
        print('usage: vendor_cte.py <folder holding cube_text_encoder.py>')
        sys.exit(3)
    src = os.path.abspath(sys.argv[1])
    todo, done = ['cube_text_encoder'], set()
    while todo:
        m = todo.pop()
        if m in done:
            continue
        done.add(m)
        todo += sorted(local_imports(os.path.join(src, m + '.py'), src) - done)
    os.makedirs(VENDOR, exist_ok=True)
    for m in sorted(done):
        a, b = os.path.join(src, m + '.py'), os.path.join(VENDOR, m + '.py')
        shutil.copy2(a, b)
        ha, hb = (hashlib.sha256(open(x, 'rb').read()).hexdigest() for x in (a, b))
        if ha != hb:
            print(f'FAIL copy of {m}.py differs')
            sys.exit(3)
        print(f'vendored {m}.py  sha256 {ha[:16]}')
    open(os.path.join(VENDOR, 'SOURCE.txt'), 'w').write(f'copied from {src}\n' + ''.join(f'{m}.py\n' for m in sorted(done)))
    print(f'{len(done)} module(s) -> {VENDOR}')


if __name__ == '__main__':
    main()
