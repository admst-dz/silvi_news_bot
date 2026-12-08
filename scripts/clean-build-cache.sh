#!/bin/sh
# Run on the deployment host with the dedicated buildx builder from the README.
set -eu
docker buildx prune --builder silvi-build --filter 'until=168h' --force
docker image prune --filter 'label=org.silvi.project=news-bot' --filter 'until=168h' --force
