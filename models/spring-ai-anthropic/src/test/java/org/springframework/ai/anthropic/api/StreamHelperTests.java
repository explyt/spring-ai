/*
 * Copyright 2025-2025 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.anthropic.api;

import java.lang.reflect.Field;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

import org.springframework.ai.anthropic.api.AnthropicApi.ChatCompletionResponse;
import org.springframework.ai.anthropic.api.AnthropicApi.ContentBlock;
import org.springframework.ai.anthropic.api.AnthropicApi.ContentBlockDeltaEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.ContentBlockStartEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.MessageDeltaEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.MessageStartEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.MessageStopEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.PingEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.Role;
import org.springframework.ai.anthropic.api.AnthropicApi.Usage;
import org.springframework.ai.anthropic.api.AnthropicApi.StreamEvent;
import org.springframework.ai.anthropic.api.StreamHelper.ChatCompletionResponseBuilder;
import org.springframework.ai.model.ModelOptionsUtils;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.AssertionsForClassTypes.assertThatThrownBy;

/**
 * Tests for {@link StreamHelper}.
 *
 * @author Ilayaperumal Gopinathan
 * @author Sun Yuhan
 */
class StreamHelperTests {

	@Test
	void testErrorEventTypeWithEmptyContentBlock() {
		AnthropicApi.ErrorEvent errorEvent = new AnthropicApi.ErrorEvent(AnthropicApi.EventType.ERROR,
				new AnthropicApi.ErrorEvent.Error("error", "error message"));
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();
		StreamHelper streamHelper = new StreamHelper();
		AnthropicApi.ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(errorEvent,
				contentBlockReference);
		assertThat(response).isNotNull();
	}

	@Test
	void testMultipleErrorEventsHandling() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		AnthropicApi.ErrorEvent firstError = new AnthropicApi.ErrorEvent(AnthropicApi.EventType.ERROR,
				new AnthropicApi.ErrorEvent.Error("validation_error", "Invalid input"));
		AnthropicApi.ErrorEvent secondError = new AnthropicApi.ErrorEvent(AnthropicApi.EventType.ERROR,
				new AnthropicApi.ErrorEvent.Error("server_error", "Internal server error"));

		AnthropicApi.ChatCompletionResponse response1 = streamHelper.eventToChatCompletionResponse(firstError,
				contentBlockReference);
		AnthropicApi.ChatCompletionResponse response2 = streamHelper.eventToChatCompletionResponse(secondError,
				contentBlockReference);

		assertThat(response1).isNotNull();
		assertThat(response2).isNotNull();
	}

	@Test
	void testMessageStartEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(10, 20, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.id()).isEqualTo("msg-1");
		assertThat(response.type()).isEqualTo("MESSAGE_START");
		assertThat(response.role()).isEqualTo(Role.ASSISTANT);
		assertThat(response.model()).isEqualTo("claude-3-5-sonnet");
		assertThat(response.usage().inputTokens()).isEqualTo(10);
		assertThat(response.usage().outputTokens()).isEqualTo(20);
	}

	@Test
	void testContentBlockStartTextEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockStartEvent.ContentBlockText textBlock = new ContentBlockStartEvent.ContentBlockText("text",
				"Hello");
		ContentBlockStartEvent textStartEvent = new ContentBlockStartEvent(AnthropicApi.EventType.CONTENT_BLOCK_START,
				0, textBlock);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(textStartEvent,
				contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("CONTENT_BLOCK_START");
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.TEXT);
		assertThat(response.content().get(0).text()).isEqualTo("Hello");
	}

	@Test
	void testContentBlockDeltaTextEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockDeltaEvent.ContentBlockDeltaText deltaText = new ContentBlockDeltaEvent.ContentBlockDeltaText(
				"text_delta", " world!");
		ContentBlockDeltaEvent deltaEvent = new ContentBlockDeltaEvent(AnthropicApi.EventType.CONTENT_BLOCK_DELTA, 0,
				deltaText);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(deltaEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("CONTENT_BLOCK_DELTA");
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.TEXT_DELTA);
		assertThat(response.content().get(0).text()).isEqualTo(" world!");
	}

	@Test
	void testMessageStopEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		MessageStopEvent stopEvent = new MessageStopEvent(AnthropicApi.EventType.MESSAGE_STOP);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(stopEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("MESSAGE_STOP");
		assertThat(response.content()).isEmpty();
		assertThat(response.stopReason()).isNull();
		assertThat(response.stopSequence()).isNull();
	}

	@Test
	void testMessageDeltaEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse initialMessage = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT,
				List.of(), "claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, initialMessage);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		MessageDeltaEvent.MessageDelta delta = new MessageDeltaEvent.MessageDelta("end_turn", null);
		MessageDeltaEvent.MessageDeltaUsage deltaUsage = new MessageDeltaEvent.MessageDeltaUsage(15);
		MessageDeltaEvent deltaEvent = new MessageDeltaEvent(AnthropicApi.EventType.MESSAGE_DELTA, delta, deltaUsage);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(deltaEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("MESSAGE_DELTA");
		assertThat(response.stopReason()).isEqualTo("end_turn");
		assertThat(response.usage().outputTokens()).isEqualTo(15);
	}

	@Test
	void cacheReadsReportedAtMessageStartSurviveMessageStop() {
		assertCacheReadsAfterMessageStop("\"cache_read_input_tokens\":50,", "", 50);
	}

	@Test
	void cacheReadsReportedAtMessageDeltaSurviveMessageStop() {
		assertCacheReadsAfterMessageStop("", "\"cache_read_input_tokens\":50,", 50);
	}

	@Test
	void cacheReadsInBothFramesAreNotAddedTogether() {
		assertCacheReadsAfterMessageStop("\"cache_read_input_tokens\":50,", "\"cache_read_input_tokens\":50,", 50);
	}

	@Test
	void explicitZeroTerminalCacheReadsReplaceStartCount() {
		assertCacheReadsAfterMessageStop("\"cache_read_input_tokens\":50,", "\"cache_read_input_tokens\":0,", 0);
	}

	private void assertCacheReadsAfterMessageStop(String startCacheUsage, String deltaCacheUsage,
			int expectedCacheReads) {
		String start = """
				{"type":"message_start","message":{"id":"msg-1","type":"message","role":"assistant",
				"model":"test-model","content":[],"usage":{%s"input_tokens":10,"output_tokens":0}}}
				""".formatted(startCacheUsage);
		String delta = """
				{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{%s"output_tokens":15}}
				""".formatted(deltaCacheUsage);
		var api = AnthropicApi.builder().apiKey("test").build();
		var response = api.parseChatCompletionStream(Flux.just(start, delta, "{\"type\":\"message_stop\"}"))
			.blockLast();
		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("MESSAGE_STOP");
		assertThat(response.usage().inputTokens()).isEqualTo(10);
		assertThat(response.usage().outputTokens()).isEqualTo(15);
		assertThat(response.usage().cacheReadInputTokens()).isEqualTo(expectedCacheReads);
	}

	@Test
	void testMessageDeltaEventCarriesGatewayPricing() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(100, 0, 30, 50);
		ChatCompletionResponse initialMessage = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT,
				List.of(), "claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, initialMessage);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		// OpenAI-compatible gateways (e.g. OhMyCode) inject price/price_with_discount
		// into the terminal message_delta usage block; they must survive the merge.
		MessageDeltaEvent.MessageDelta delta = new MessageDeltaEvent.MessageDelta("end_turn", null);
		MessageDeltaEvent.MessageDeltaUsage deltaUsage = new MessageDeltaEvent.MessageDeltaUsage(15, "0.0123",
				"0.0045");
		MessageDeltaEvent deltaEvent = new MessageDeltaEvent(AnthropicApi.EventType.MESSAGE_DELTA, delta, deltaUsage);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(deltaEvent, contentBlockReference);

		assertThat(response.usage().outputTokens()).isEqualTo(15);
		// Token counts from message_start survive alongside the injected pricing.
		assertThat(response.usage().inputTokens()).isEqualTo(100);
		assertThat(response.usage().cacheReadInputTokens()).isEqualTo(50);
		assertThat(response.usage().price()).isEqualTo("0.0123");
		assertThat(response.usage().priceWithDiscount()).isEqualTo("0.0045");
	}

	@Test
	void testPingEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		PingEvent pingEvent = new PingEvent(AnthropicApi.EventType.PING);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(pingEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("PING");
		assertThat(response.content()).isEmpty();
	}

	@Test
	void testToolUseAggregateEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		AnthropicApi.ToolUseAggregationEvent toolEvent = new AnthropicApi.ToolUseAggregationEvent();

		ContentBlockStartEvent.ContentBlockToolUse toolUse = new ContentBlockStartEvent.ContentBlockToolUse("tool_use",
				"tool-1", "calculator", Map.of("operation", "add", "x", 2, "y", 3));

		try {
			Field toolContentBlocksField = AnthropicApi.ToolUseAggregationEvent.class
				.getDeclaredField("toolContentBlocks");
			toolContentBlocksField.setAccessible(true);
			@SuppressWarnings("unchecked")
			List<ContentBlockStartEvent.ContentBlockToolUse> toolContentBlocks = (List<ContentBlockStartEvent.ContentBlockToolUse>) toolContentBlocksField
				.get(toolEvent);
			toolContentBlocks.add(toolUse);

			Field indexField = AnthropicApi.ToolUseAggregationEvent.class.getDeclaredField("index");
			indexField.setAccessible(true);
			indexField.set(toolEvent, 0);

			Field idField = AnthropicApi.ToolUseAggregationEvent.class.getDeclaredField("id");
			idField.setAccessible(true);
			idField.set(toolEvent, "tool-1");

			Field nameField = AnthropicApi.ToolUseAggregationEvent.class.getDeclaredField("name");
			nameField.setAccessible(true);
			nameField.set(toolEvent, "calculator");
		}
		catch (Exception e) {
			throw new RuntimeException(e);
		}

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(toolEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.TOOL_USE);
		assertThat(response.content().get(0).id()).isEqualTo("tool-1");
		assertThat(response.content().get(0).name()).isEqualTo("calculator");
		assertThat(response.content().get(0).input()).containsEntry("operation", "add");
	}

	@Test
	void testContentBlockStartThinkingEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockStartEvent.ContentBlockThinking thinkingBlock = new ContentBlockStartEvent.ContentBlockThinking(
				"thinking", "Initial thinking content", "signature123");
		ContentBlockStartEvent thinkingStartEvent = new ContentBlockStartEvent(
				AnthropicApi.EventType.CONTENT_BLOCK_START, 0, thinkingBlock);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(thinkingStartEvent,
				contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("CONTENT_BLOCK_START");
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.THINKING);
		assertThat(response.content().get(0).thinking()).isEqualTo("Initial thinking content");
		assertThat(response.content().get(0).signature()).isEqualTo("signature123");
	}

	@Test
	void testContentBlockDeltaThinkingEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockDeltaEvent.ContentBlockDeltaThinking deltaThinking = new ContentBlockDeltaEvent.ContentBlockDeltaThinking(
				"thinking_delta", "Additional thinking content");
		ContentBlockDeltaEvent deltaEvent = new ContentBlockDeltaEvent(AnthropicApi.EventType.CONTENT_BLOCK_DELTA, 0,
				deltaThinking);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(deltaEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("CONTENT_BLOCK_DELTA");
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.THINKING_DELTA);
		assertThat(response.content().get(0).thinking()).isEqualTo("Additional thinking content");
	}

	@Test
	void testContentBlockDeltaSignatureEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockDeltaEvent.ContentBlockDeltaSignature deltaSignature = new ContentBlockDeltaEvent.ContentBlockDeltaSignature(
				"signature_delta", "signature456");
		ContentBlockDeltaEvent deltaEvent = new ContentBlockDeltaEvent(AnthropicApi.EventType.CONTENT_BLOCK_DELTA, 0,
				deltaSignature);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(deltaEvent, contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.type()).isEqualTo("CONTENT_BLOCK_DELTA");
		assertThat(response.content()).hasSize(1);
		assertThat(response.content().get(0).type()).isEqualTo(ContentBlock.Type.SIGNATURE_DELTA);
		assertThat(response.content().get(0).signature()).isEqualTo("signature456");
	}

	@Test
	void testContentBlockStopEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		AnthropicApi.ContentBlockStopEvent stopEvent = new AnthropicApi.ContentBlockStopEvent(
				AnthropicApi.EventType.CONTENT_BLOCK_STOP, 0);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(stopEvent, contentBlockReference);

		assertThat(response).isNotNull();
	}

	@Test
	void serverToolUseStartEventDeserializesInsteadOfThrowing() {
		// Regression: a real web_search server_tool_use start frame used to fail
		// deserialization with InvalidTypeIdException (known ids:
		// text/tool_use/thinking),
		// aborting the whole dual-carry stream. It must now parse into the tolerant
		// UnknownContentBlock fallback.
		String frame = ("{'type':'content_block_start','index':1,'content_block':{'type':'server_tool_use',"
				+ "'id':'srvtoolu_01','name':'web_search','input':{}}}")
			.replace('\'', '"');

		StreamEvent event = ModelOptionsUtils.jsonToObject(frame, StreamEvent.class);

		assertThat(event).isInstanceOf(ContentBlockStartEvent.class);
		ContentBlockStartEvent start = (ContentBlockStartEvent) event;
		assertThat(start.contentBlock().type()).isEqualTo("server_tool_use");
	}

	@Test
	void citationsDeltaEventDeserializesInsteadOfThrowing() {
		// Regression: a web_search citations_delta frame used to fail deserialization
		// (known delta ids: text_delta/input_json_delta/thinking_delta/signature_delta),
		// aborting the stream. It must now parse into the tolerant
		// UnknownContentBlockDelta.
		String frame = ("{'type':'content_block_delta','index':4,'delta':{'type':'citations_delta',"
				+ "'citation':{'type':'web_search_result_location','url':'https://example.com'}}}")
			.replace('\'', '"');

		StreamEvent event = ModelOptionsUtils.jsonToObject(frame, StreamEvent.class);

		assertThat(event).isInstanceOf(ContentBlockDeltaEvent.class);
		ContentBlockDeltaEvent delta = (ContentBlockDeltaEvent) event;
		assertThat(delta.delta().type()).isEqualTo("citations_delta");
	}

	@Test
	void testUnsupportedContentBlockType() {
		// Unknown block types
		// server_tool_use / web_search_tool_result) must NOT abort the stream. The typed
		// reconstruction skips them (empty content) while the raw passthrough carries the
		// verbatim payload.
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockStartEvent.ContentBlockBody unsupportedBlock = () -> "server_tool_use";

		ContentBlockStartEvent unsupportedEvent = new ContentBlockStartEvent(AnthropicApi.EventType.CONTENT_BLOCK_START,
				0, unsupportedBlock);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(unsupportedEvent,
				contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.content()).isEmpty();
	}

	@Test
	void testUnsupportedContentBlockDeltaType() {
		// Unknown delta types (e.g. citations_delta from server-side web_search) must NOT
		// abort the stream. The typed reconstruction skips them (empty content) while the
		// raw passthrough carries the verbatim payload.
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		ContentBlockDeltaEvent.ContentBlockDeltaBody unsupportedDelta = () -> "citations_delta";

		ContentBlockDeltaEvent unsupportedEvent = new ContentBlockDeltaEvent(AnthropicApi.EventType.CONTENT_BLOCK_DELTA,
				0, unsupportedDelta);

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(unsupportedEvent,
				contentBlockReference);

		assertThat(response).isNotNull();
		assertThat(response.content()).isEmpty();
	}

	@Test
	void testToolUseAggregationWithEmptyToolContentBlocks() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		Usage usage = new Usage(0, 0, null, null);
		ChatCompletionResponse message = new ChatCompletionResponse("msg-1", "message", Role.ASSISTANT, List.of(),
				"claude-3-5-sonnet", null, null, usage);
		MessageStartEvent startEvent = new MessageStartEvent(AnthropicApi.EventType.MESSAGE_START, message);
		streamHelper.eventToChatCompletionResponse(startEvent, contentBlockReference);

		AnthropicApi.ToolUseAggregationEvent toolEvent = new AnthropicApi.ToolUseAggregationEvent();

		try {
			Field toolContentBlocksField = AnthropicApi.ToolUseAggregationEvent.class
				.getDeclaredField("toolContentBlocks");
			toolContentBlocksField.setAccessible(true);
			@SuppressWarnings("unchecked")
			List<ContentBlockStartEvent.ContentBlockToolUse> toolContentBlocks = (List<ContentBlockStartEvent.ContentBlockToolUse>) toolContentBlocksField
				.get(toolEvent);
			toolContentBlocks.clear(); // 清空列表

			Field indexField = AnthropicApi.ToolUseAggregationEvent.class.getDeclaredField("index");
			indexField.setAccessible(true);
			indexField.set(toolEvent, null);
		}
		catch (Exception e) {
			throw new RuntimeException(e);
		}

		ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(toolEvent, contentBlockReference);

		assertThat(response).isNotNull();
	}

	@Test
	void testMergeToolUseEventsWithNonToolUseAggregationEvent() {
		StreamHelper streamHelper = new StreamHelper();

		AnthropicApi.StreamEvent previousEvent = new AnthropicApi.PingEvent(AnthropicApi.EventType.PING);
		AnthropicApi.StreamEvent currentEvent = new AnthropicApi.PingEvent(AnthropicApi.EventType.PING);

		AnthropicApi.StreamEvent result = streamHelper.mergeToolUseEvents(previousEvent, currentEvent);

		assertThat(result).isEqualTo(currentEvent);
	}

	@Test
	void testIsToolUseStartWithNullEvent() {
		StreamHelper streamHelper = new StreamHelper();
		assertThat(streamHelper.isToolUseStart(null)).isFalse();
	}

	@Test
	void testIsToolUseStartWithNonContentBlockStartEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AnthropicApi.PingEvent pingEvent = new AnthropicApi.PingEvent(AnthropicApi.EventType.PING);
		assertThat(streamHelper.isToolUseStart(pingEvent)).isFalse();
	}

	@Test
	void testIsToolUseFinishWithNullEvent() {
		StreamHelper streamHelper = new StreamHelper();
		assertThat(streamHelper.isToolUseFinish(null)).isFalse();
	}

	@Test
	void testIsToolUseFinishWithNonContentBlockStopEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AnthropicApi.PingEvent pingEvent = new AnthropicApi.PingEvent(AnthropicApi.EventType.PING);
		assertThat(streamHelper.isToolUseFinish(pingEvent)).isFalse();
	}

	@Test
	void testIsToolUseFinishWithContentBlockStopEvent() {
		StreamHelper streamHelper = new StreamHelper();
		AnthropicApi.ContentBlockStopEvent stopEvent = new AnthropicApi.ContentBlockStopEvent(
				AnthropicApi.EventType.CONTENT_BLOCK_STOP, 0);
		assertThat(streamHelper.isToolUseFinish(stopEvent)).isTrue();
	}

	@Test
	void testPingEventHandling() {
		StreamHelper streamHelper = new StreamHelper();
		AtomicReference<ChatCompletionResponseBuilder> contentBlockReference = new AtomicReference<>();

		AnthropicApi.PingEvent pingEvent = new AnthropicApi.PingEvent(AnthropicApi.EventType.PING);

		AnthropicApi.ChatCompletionResponse response = streamHelper.eventToChatCompletionResponse(pingEvent,
				contentBlockReference);

		assertThat(response).isNotNull();
	}

}
