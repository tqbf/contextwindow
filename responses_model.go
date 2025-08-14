package contextwindow

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/openai/openai-go/v2"
	"github.com/openai/openai-go/v2/option"
	"github.com/openai/openai-go/v2/packages/param"
	"github.com/openai/openai-go/v2/responses"
	"github.com/openai/openai-go/v2/shared"
)

type OpenAIResponsesModel struct {
	client       *openai.Client
	model        shared.ResponsesModel
	middleware   []Middleware
	toolExecutor ToolExecutor
}

func NewOpenAIResponsesModel(model shared.ResponsesModel) (*OpenAIResponsesModel, error) {
	if os.Getenv("OPENAI_API_KEY") == "" {
		return nil, fmt.Errorf("OPENAI_API_KEY not set")
	}
	client := openai.NewClient(option.WithAPIKey(os.Getenv("OPENAI_API_KEY")))
	return &OpenAIResponsesModel{client: &client, model: model}, nil
}

func (o *OpenAIResponsesModel) MaxTokens() int {
	return 128_000
}

func (o *OpenAIResponsesModel) SetMiddleware(middleware []Middleware) {
	o.middleware = middleware
}

func (o *OpenAIResponsesModel) SetToolExecutor(executor ToolExecutor) {
	o.toolExecutor = executor
}

func encodeMessage(msg, src string) responses.ResponseInputItemUnionParam {
	// this is fucking satanic
	ricups := []responses.ResponseInputContentUnionParam{}
	ricups = append(ricups, responses.ResponseInputContentParamOfInputText(msg))
	return responses.ResponseInputItemParamOfInputMessage(ricups, src)
}

// 	content := make([]responses.ResponseInputContentUnionParam, 0, len(message.Content))

// 	for _, block := range message.Content {
// 		item, err := EncodeUserContentBlock(block)
// 		if err != nil {
// 			return responses.ResponseInputItemUnionParam{}, fmt.Errorf("failed to encode content block: %w", err)
// 		}
// 		if item != nil {
// 			content = append(content, *item)
// 		}
// 	}

// 	return responses.ResponseInputItemParamOfInputMessage(content, "user"), nil
// }

func (o *OpenAIResponsesModel) Call(
	ctx context.Context,
	inputs []Record,
) ([]Record, int, error) {
	var availableTools []ToolDefinition
	if o.toolExecutor != nil {
		availableTools = o.toolExecutor.GetRegisteredTools()
	}

	inputMessages := o.convertRecordsToInput(inputs)
	toolParams := getResponsesToolParamsFromDefinitions(availableTools)

	params := responses.ResponseNewParams{
		Input: responses.ResponseNewParamsInputUnion{
			OfString: param.NewOpt(inputMessages),
		},
		Model:             o.model,
		Tools:             toolParams,
		ParallelToolCalls: param.NewOpt(true),
	}

	resp, err := o.client.Responses.New(ctx, params)
	if err != nil {
		return nil, 0, fmt.Errorf("OpenAI responses: %w", err)
	}

	var (
		events         []Record
		toolCallsFound = false
	)

	hasToolCall := func(r []responses.ResponseOutputItemUnion) bool {
		for _, it := range r {
			if it.Type == "function_call" {
				return true
			}
		}

		return false
	}

	toolCallsFound = hasToolCall(resp.Output)

	rawToolCall := func(it *responses.ResponseOutputItemUnion) string {
		for _, m := range o.middleware {
			m.OnToolCall(ctx, it.Name, it.Arguments)
		}

		out, err := o.toolExecutor.ExecuteTool(ctx, it.Name, json.RawMessage(it.Arguments))
		if err != nil {
			out = fmt.Sprintf("error: %s", err)
		}

		for _, m := range o.middleware {
			m.OnToolResult(ctx, it.Name, out, err)
		}

		return out
	}

	type responseItem = responses.ResponseOutputItemUnion
	type toolResult struct {
		item   responseItem
		output string
	}

	nextCallInputs := []responses.ResponseInputItemUnionParam{
		encodeMessage(inputMessages, "user"),
	}

	for toolCallsFound {
		toolResults := []toolResult{}
		var assistantTurn []responses.ResponseInputItemUnionParam

		for _, lastResponseItem := range resp.Output {
			if lastResponseItem.Type == "function_call" {
				var (
					out  = rawToolCall(&lastResponseItem)
					call = fmt.Sprintf("%s(%s)", lastResponseItem.Name, lastResponseItem.Arguments)
				)

				// save the tool call & output to the database
				events = append(events, Record{
					Source:    ToolCall,
					Content:   call,
					Live:      true,
					EstTokens: tokenCount(call),
				})
				events = append(events, Record{
					Source:    ToolOutput,
					Content:   out,
					Live:      true,
					EstTokens: tokenCount(out),
				})

				toolResults = append(toolResults, toolResult{
					item:   lastResponseItem,
					output: out,
				})

				assistantTurn = append(assistantTurn, responses.ResponseInputItemUnionParam{
					OfFunctionCall: &responses.ResponseFunctionToolCallParam{
						CallID:    lastResponseItem.CallID,
						Name:      lastResponseItem.Name,
						Arguments: lastResponseItem.Arguments,
					},
				})
			}
		}

		// Add assistant turn to history
		nextCallInputs = append(nextCallInputs, assistantTurn...)

		// Add tool results to history
		for _, toolResult := range toolResults {
			output := responses.ResponseInputItemParamOfFunctionCallOutput(toolResult.item.CallID, toolResult.output)
			nextCallInputs = append(nextCallInputs, output)
		}

		params.Input = responses.ResponseNewParamsInputUnion{
			OfInputItemList: nextCallInputs,
		}
		params.PreviousResponseID = param.NewOpt(resp.ID)

		resp, err = o.client.Responses.New(ctx, params)
		if err != nil {
			return nil, 0, fmt.Errorf("OpenAI responses (tool call): %w", err)
		}

		toolCallsFound = hasToolCall(resp.Output)
	}

	content := resp.OutputText()
	events = append(events, Record{
		Source:    ModelResp,
		Content:   content,
		Live:      true,
		EstTokens: tokenCount(content),
	})

	tokensUsed := int(resp.Usage.TotalTokens)
	return events, tokensUsed, nil
}

func (o *OpenAIResponsesModel) convertRecordsToInput(inputs []Record) string {
	var parts []string
	for _, rec := range inputs {
		switch rec.Source {
		case SystemPrompt:
			parts = append([]string{"System: " + rec.Content}, parts...)
		case Prompt:
			parts = append(parts, "User: "+rec.Content)
		case ModelResp:
			parts = append(parts, "Assistant: "+rec.Content)
		case ToolCall:
			parts = append(parts, "Tool Call: "+rec.Content)
		case ToolOutput:
			parts = append(parts, "Tool Output: "+rec.Content)
		}
	}
	return strings.Join(parts, "\n")
}

func getResponsesToolParamsFromDefinitions(availableTools []ToolDefinition) []responses.ToolUnionParam {
	var toolParams []responses.ToolUnionParam
	for _, tool := range availableTools {
		if funcDef, ok := tool.Definition.(openai.FunctionDefinitionParam); ok {
			functionTool := responses.FunctionToolParam{
				Name:       funcDef.Name,
				Parameters: funcDef.Parameters,
				Strict:     funcDef.Strict,
			}
			if funcDef.Description.Valid() {
				functionTool.Description = funcDef.Description
			}
			toolParams = append(toolParams, responses.ToolUnionParam{
				OfFunction: &functionTool,
			})
		}
	}
	return toolParams
}
