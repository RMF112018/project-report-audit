# -*- mode: python ; coding: utf-8 -*-
import os, sys
from PyInstaller.utils.hooks import collect_submodules, collect_data_files, copy_metadata

block_cipher = None
hidden = collect_submodules('streamlit')
data   = collect_data_files('streamlit') + collect_data_files('hb_packager') + copy_metadata('streamlit')

a = Analysis(
    ['hb_packager/app_main.py'],
    pathex=[],
    binaries=[],
    datas=data,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, a.binaries, a.zipfiles, a.datas,
    name='HB Packager',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

app = BUNDLE(
    exe,
    name='HB Packager.app',
    icon=None,
    bundle_identifier='com.yourorg.hbpackager'
)


