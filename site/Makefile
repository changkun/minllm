# The site at a second address, changkun.de/minllm/. The Latere app builds it
# into dist/ for the root of minllm.latere.site (latere-app.yaml); this build
# starts every address with /minllm/ and goes to a directory of its own, so
# that the two never mix. It is built from the working tree, with the Chinese
# edition under zh/ when docs/zh/ or README.zh.md has any of it; STRICT_ZH=1
# make site stops unless all of it is there (build.mjs).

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
