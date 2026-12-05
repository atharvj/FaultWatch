FAULTWATCH_PORT ?= 8000

.PHONY: setup train watch demo replay test stop

setup:
	uv sync --locked

train:
	uv run --locked faultwatch fetch
	uv run --locked faultwatch train

watch:
	uv run --locked faultwatch fetch
	@test -s artifacts/fd001-v1/manifest.json || uv run --locked faultwatch train
	uv run --locked faultwatch serve --port $(FAULTWATCH_PORT)

demo:
	FAULTWATCH_PORT=$(FAULTWATCH_PORT) docker compose up --build --wait

replay:
	uv run --locked faultwatch replay --url http://127.0.0.1:$(FAULTWATCH_PORT)

test:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked pytest -q

stop:
	docker compose --profile monitoring --profile cache --profile kafka --profile rag down

KIND ?= kind
KUBECTL = kubectl --kubeconfig .local/kubeconfig --context kind-faultwatch --namespace faultwatch

.PHONY: kind-up kind-forward kind-down

kind-up:
	KIND="$(KIND)" ./infra/kind/up.sh

kind-forward:
	$(KUBECTL) port-forward --address 127.0.0.1 service/api 18000:8000

kind-down:
	$(KIND) delete cluster --name faultwatch --kubeconfig .local/kubeconfig

.PHONY: observe cache benchmark

observe:
	FAULTWATCH_PORT=$(FAULTWATCH_PORT) docker compose --profile monitoring up --build --wait

cache:
	FAULTWATCH_PORT=$(FAULTWATCH_PORT) FAULTWATCH_REDIS_URL=redis://redis:6379/0 docker compose --profile monitoring --profile cache up --build --wait

benchmark:
	uv run --locked python scripts/benchmark_api.py --url http://127.0.0.1:$(FAULTWATCH_PORT)
