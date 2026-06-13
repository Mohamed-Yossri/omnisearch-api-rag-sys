COMPOSE := docker compose
MODEL ?= llama3.2:3b

.PHONY: up down restart logs ps rebuild pull-model clean help

help:        ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

up:          ## Build and start the full stack
	$(COMPOSE) up -d --build

down:        ## Stop and remove containers (keeps volumes/data/models)
	$(COMPOSE) down

restart:     ## Restart all services
	$(COMPOSE) restart

logs:        ## Tail logs from all services
	$(COMPOSE) logs -f

ps:          ## Show service status
	$(COMPOSE) ps

rebuild:     ## Rebuild and restart backend, worker and frontend
	$(COMPOSE) up -d --build backend worker frontend

pull-model:  ## Pull an Ollama model: make pull-model MODEL=qwen2.5:3b
	$(COMPOSE) exec ollama ollama pull $(MODEL)

clean:       ## Remove dangling (<none>) images to reclaim disk
	docker image prune -f
