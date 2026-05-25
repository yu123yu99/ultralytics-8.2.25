
import py_compile
import sys
import os

files = []
with open('all_py_files.txt', 'r', encoding='gbk') as f:
    files = [line.strip() for line in f.readlines()]

error_files = []
for f in files:
    try:
        py_compile.compile(f, doraise=True)
    except Exception as e:
        error_files.append((f, str(e)))

with open('compile_errors.txt', 'w', encoding='utf-8') as f:
    for file, err in error_files:
        f.write(f"FILE: {file}\nERROR: {err}\n{'-'*40}\n")

print(f"Total error files: {len(error_files)}")
