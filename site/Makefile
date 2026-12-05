# The site at a second address, changkun.de/minllm/. The Latere app builds it
# into dist/ for the root of minllm.latere.site (latere-app.yaml); this build
# starts every address with /minllm/ and goes to a directory of its own, so
# that the two never mix. It is built from the working tree.

HOST ?= changkunde
DEST ?= /www/changkun.de/minllm/
OUT ?= dist-changkun

node_modules:
	npm ci

site: | node_modules
	SITE_BASE=/minllm/ node build.mjs $(OUT)

deploy: site
	rsync -az --delete $(OUT)/ $(HOST):$(DEST)
	@echo "published to https://changkun.de/minllm/"

.PHONY: site deploy
