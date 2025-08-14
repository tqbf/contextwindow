# ContextWindow: The Guts (or maybe spleen) Of An Agent

(these don't work yet)
[![Go Report Card](https://goreportcard.com/badge/github.com/superfly/contextwindow)](https://goreportcard.com/report/github.com/tqbf/contextwindow)
[![GoDoc](https://godoc.org/github.com/superfly/contextwindow?status.svg)](https://godoc.org/github.com/superfly/contextwindow)

**ContextWindow** is a Go library designed to manage the lifecycle of conversations with Large Language Models (LLMs). It provides a  framework for tracking, storing, and compacting conversational history, ensuring that context windows don't overflow while preserving long-term memory.

It is a library, not a standalone application, and is intended to be integrated into larger systems that interact with LLMs for agentic or conversational purposes.

## Features

- **Persistent History**: All interactions (prompts, model responses, tool calls) are durably stored in a local SQLite database.
- **Pluggable Models**: A `Model` interface allows you to use different LLM providers (OpenAI, Anthropic, etc.) with minimal effort.
- **Automatic Compaction**: When the context window approaches its limit, the library can summarize older interactions to save tokens, using a designated `Summarizer` model.
- **Tool Call Management**: First-class support for logging agentic tool calls and their outputs.
- **Live vs. Dead Records**: Intelligently marks records as "live" (to be sent in the next LLM call) or "dead" (preserved for history but not sent), keeping prompts concise.
- **Metrics & Observability**: Built-in counters for tracking LLM calls, token usage, and context window utilization with UI-friendly APIs.

## Core Concepts

- **`ContextWindow`**: The main entry point. It orchestrates the entire lifecycle of a conversation.
- **`Record`**: A single entry in the conversation history. It can be a user prompt, a model response, a tool call, or a tool's output.
- **`Live` vs. `Dead`**: `Live` records are part of the active conversation sent to the LLM. As the context window fills, older records are marked as `Dead` and replaced by a summary, preserving memory without consuming tokens.
- **`Model`**: An interface representing an LLM that can be called with a sequence of records.
- **`Summarizer`**: A special-purpose `Model` that condenses a series of records into a concise summary.

## Installation

```sh
go get github.com/superfly/contextwindow
```

## Quick Start

Here is a simple example of how to use the library. This assumes you have a `Model` implementation (like the included `openai_model.go`).

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/superfly/contextwindow"
	"github.com/openai/go-openai" // Assuming an OpenAI model implementation
)

func main() {
	ctx := context.Background()

	// 1. Configure your model and summarizer
	apiKey := "sk-your-openai-api-key"
	model, err := openai.New(apiKey, "gpt-4")
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	summarizerModel, err := openai.New(apiKey, "gpt-3.5-turbo")
	if err != nil {
		log.Fatalf("Failed to create summarizer: %v", err)
	}

	// 2. Initialize the ContextWindow
	// This creates a new conversation history, backed by an in-memory SQLite DB.
	// For persistence, provide a file path: contextwindow.New(model, summarizerModel, "/path/to/your.db")
	cw, err := contextwindow.New(model, summarizerModel, "")
	if err != nil {
		log.Fatalf("Failed to create context window: %v", err)
	}
	defer cw.Close()

	// 3. Add a user prompt
	prompt := "What is the Go programming language?"
	fmt.Printf("-> User: %s
", prompt)
	if err := cw.AddPrompt(ctx, prompt); err != nil {
		log.Fatalf("Failed to add prompt: %v", err)
	}

	// 4. Call the model to get a response
	response, err := cw.CallModel(ctx)
	if err != nil {
		log.Fatalf("Failed to call model: %v", err)
	}
	fmt.Printf("<- Model: %s
", response)

	// 5. The conversation continues...
	// All history is automatically managed.
	nextPrompt := "What are its key features for concurrent programming?"
    fmt.Printf("-> User: %s
", nextPrompt)
	if err := cw.AddPrompt(ctx, nextPrompt); err != nil {
		log.Fatalf("Failed to add prompt: %v", err)
	}

	response, err = cw.CallModel(ctx)
	if err != nil {
		log.Fatalf("Failed to call model: %v", err)
	}
	fmt.Printf("<- Model: %s
", response)

	// 6. Print token usage (great for UI displays)
	usage, err := cw.TokenUsage()
	if err != nil {
		log.Fatalf("Failed to get token usage: %v", err)
	}
	fmt.Printf("
--- Token Usage ---
")
	fmt.Printf("Live tokens: %d/%d (%.1f%%)
", usage.Live, usage.Max, usage.Percent*100)
	fmt.Printf("Total tokens used: %d
", usage.Total)
}
```

## API Overview

### `type ContextWindow`

The central type for managing a conversation.

- `New(model, summarizer Model, dbPath string) (*ContextWindow, error)`: Creates a new window.
- `AddPrompt(ctx, text string) error`: Adds a user prompt to the history.
- `AddToolCall(ctx, name, args string) error`: Logs a tool call.
- `AddToolOutput(ctx, output string) error`: Logs the result of a tool call.
- `CallModel(ctx) (string, error)`: Sends the live context to the LLM and gets a response.
- `TokenUsage() (TokenUsage, error)`: Returns current token usage optimized for UI display.
- `LiveTokens() (int, error)`: Returns tokens currently in the context window.
- `TotalTokens() int`: Returns cumulative tokens used across all model calls.
- `MaxTokens() int` / `SetMaxTokens(int)`: Get/set maximum tokens allowed in context.

### `type Model interface`

The interface that all LLM providers must implement.

- `Call(ctx, inputs []Record) (reply string, tokensUsed int, err error)`: Executes the LLM call.

## OpenAI API Support

The library includes two OpenAI model implementations:

### Completions API (Default)
```go
model, err := contextwindow.NewOpenAIModel(shared.ChatModelGPT4o)
```

### Responses API 
```go
model, err := contextwindow.NewOpenAIResponsesModel(shared.ResponsesModelO1Pro)
```

Both models implement the same `Model`, `ToolCapable`, and `MiddlewareCapable` interfaces, so they can be used interchangeably.

### Using in cmd/agent

The included agent command supports both APIs:

```bash
# Use Completions API (default)
go run ./cmd/agent

# Use Responses API
go run ./cmd/agent -responses
```

The Responses API is useful for models that are only available through that endpoint, such as the o-series reasoning models.
