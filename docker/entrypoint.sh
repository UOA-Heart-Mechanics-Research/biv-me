#!/bin/sh
# Entrypoint for the biv-me image.
#   demo      copy the bundled patient1 DICOMs into /data/dicoms (if missing) and run main.py on it
#   notebook  serve JupyterLab (main_interactive.ipynb) on port 8888
#   anything else runs as given, e.g. the default `python main.py -config configs/config.toml`
set -e

case "$1" in
    demo)
        shift
        mkdir -p /data/dicoms
        [ -d /data/dicoms/patient1 ] || cp -r /opt/biv-me/demo/dicoms/patient1 /data/dicoms/
        exec python main.py -config configs/config.toml -case patient1 "$@"
        ;;
    notebook)
        shift
        exec jupyter lab --ip=0.0.0.0 --no-browser --allow-root --ServerApp.root_dir=/opt/biv-me/src/bivme "$@"
        ;;
    *)
        exec "$@"
        ;;
esac
