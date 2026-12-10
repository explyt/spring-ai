/*
 * Copyright 2023-2025 the original author or authors.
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

package org.springframework.ai.anthropic;

import java.util.List;

import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

import org.springframework.ai.anthropic.api.AnthropicApi;
import org.springframework.ai.anthropic.api.AnthropicApi.ChatCompletionRequest;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.DualStreamItem;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.http.HttpHeaders;
import org.springframework.http.codec.ServerSentEvent;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.spy;

/**
 * The usage that {@link AnthropicChatModel} hands to callers on its streaming paths, for
 * a gateway-shaped stream whose input and cache counts arrive only in the terminal
 * {@code message_delta} (message_start carries 0, an estimate, or no usage at all). Only
 * the HTTP layer is faked; the real SSE parse runs.
 */
class AnthropicChatModelStreamDeltaUsageTests {

	private static final String MODEL = "claude-sonnet-4-5";

	private static final String RAW_BODY = "{\"max_tokens\":100,\"messages\":[]}";

	private static String messageStart(String usageJson) {
		String usage = usageJson == null ? "" : ",\"usage\":{" + usageJson + "}";
		return "{\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\","
				+ "\"role\":\"assistant\",\"content\":[],\"model\":\"" + MODEL + "\"" + usage + "}}";
	}

	private static final String CONTENT_BLOCK_START = "{\"type\":\"content_block_start\",\"index\":0,"
			+ "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";

	private static final String CONTENT_BLOCK_DELTA = "{\"type\":\"content_block_delta\",\"index\":0,"
			+ "\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello there\"}}";

	private static final String CONTENT_BLOCK_STOP = "{\"type\":\"content_block_stop\",\"index\":0}";

	private static String messageDelta(String usageJson) {
		return "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{" + usageJson + "}}";
	}

	private static final String MESSAGE_STOP = "{\"type\":\"message_stop\"}";

	/** Gateway delta: every count and both prices arrive only here. */
	private static final String GATEWAY_DELTA_USAGE = "\"input_tokens\":1234,\"cache_creation_input_tokens\":300,"
			+ "\"cache_read_input_tokens\":5000,\"output_tokens\":42,"
			+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\"";

	/** Delta with input count and prices, but no cache counts. */
	private static final String PARTIAL_DELTA_USAGE = "\"input_tokens\":1234,\"output_tokens\":42,"
			+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\"";

	private static List<String> frames(String startUsageJson, String deltaUsageJson) {
		return List.of(messageStart(startUsageJson), CONTENT_BLOCK_START, CONTENT_BLOCK_DELTA, CONTENT_BLOCK_STOP,
				messageDelta(deltaUsageJson), MESSAGE_STOP);
	}

	private static String eventName(String json) {
		int i = json.indexOf("\"type\":\"") + 8;
		return json.substring(i, json.indexOf('"', i));
	}

	private static AnthropicChatModel chatModel(AnthropicApi api) {
		return AnthropicChatModel.builder()
			.anthropicApi(api)
			.defaultOptions(AnthropicChatOptions.builder().model(MODEL).maxTokens(4096).build())
			.build();
	}

	/** Model whose HTTP calls are replaced; all three streaming endpoints are faked. */
	private static AnthropicChatModel fakedModel(List<String> frames) {
		AnthropicApi api = spy(AnthropicApi.builder().apiKey("test").build());
		Flux<ServerSentEvent<String>> sse = Flux.fromIterable(frames)
			.map(f -> ServerSentEvent.builder(f).event(eventName(f)).build());
		doReturn(sse).when(api).chatCompletionStreamRawSse(anyString(), any());
		doReturn(Flux.defer(() -> api.parseChatCompletionStream(Flux.fromIterable(frames)))).when(api)
			.chatCompletionStream(any(ChatCompletionRequest.class), any(HttpHeaders.class));
		doReturn(Flux.defer(() -> api.parseChatCompletionStream(Flux.fromIterable(frames)))).when(api)
			.chatCompletionStreamRaw(anyString(), any(HttpHeaders.class));
		return chatModel(api);
	}

	private static ChatResponse lastOfPassthrough(List<String> frames) {
		List<ChatResponse> typed = fakedModel(frames).streamRawPassthrough(new Prompt("hi"), RAW_BODY)
			.filter(DualStreamItem.TypedChunk.class::isInstance)
			.map(item -> ((DualStreamItem.TypedChunk) item).response())
			.collectList()
			.block();
		assertThat(typed).isNotEmpty();
		return typed.get(typed.size() - 1);
	}

	private static ChatResponse lastOfStream(List<String> frames) {
		List<ChatResponse> responses = fakedModel(frames).stream(new Prompt("hi")).collectList().block();
		assertThat(responses).isNotEmpty();
		return responses.get(responses.size() - 1);
	}

	private static ChatResponse lastOfStreamRaw(List<String> frames) {
		List<ChatResponse> responses = fakedModel(frames).streamRaw(new Prompt("hi"), RAW_BODY).collectList().block();
		assertThat(responses).isNotEmpty();
		return responses.get(responses.size() - 1);
	}

	private static void assertGatewayDeltaUsage(ChatResponse last) {
		assertThat(last.getMetadata().get("type").toString()).isEqualTo("MESSAGE_STOP");
		Usage usage = last.getMetadata().getUsage();
		assertThat(usage.getPromptTokens()).isEqualTo(1234);
		assertThat(usage.getCompletionTokens()).isEqualTo(42);
		assertThat(usage.getTotalTokens()).isEqualTo(1234 + 42);
		assertThat(usage.getNativeUsage()).isInstanceOf(AnthropicApi.Usage.class);
		AnthropicApi.Usage nativeUsage = (AnthropicApi.Usage) usage.getNativeUsage();
		assertThat(nativeUsage.inputTokens()).isEqualTo(1234);
		assertThat(nativeUsage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(nativeUsage.cacheReadInputTokens()).isEqualTo(5000);
		assertThat(nativeUsage.outputTokens()).isEqualTo(42);
		assertThat(nativeUsage.price()).isEqualTo("0.0123");
		assertThat(nativeUsage.priceWithDiscount()).isEqualTo("0.0045");
	}

	private static void assertPartialDeltaUsageWithoutStartUsage(ChatResponse last) {
		assertThat(last.getMetadata().get("type").toString()).isEqualTo("MESSAGE_STOP");
		Usage usage = last.getMetadata().getUsage();
		assertThat(usage.getPromptTokens()).isEqualTo(1234);
		assertThat(usage.getCompletionTokens()).isEqualTo(42);
		AnthropicApi.Usage nativeUsage = (AnthropicApi.Usage) usage.getNativeUsage();
		assertThat(nativeUsage.inputTokens()).isEqualTo(1234);
		assertThat(nativeUsage.cacheCreationInputTokens()).isNull();
		assertThat(nativeUsage.cacheReadInputTokens()).isNull();
		assertThat(nativeUsage.price()).isEqualTo("0.0123");
		assertThat(nativeUsage.priceWithDiscount()).isEqualTo("0.0045");
	}

	// --- streamRawPassthrough ---

	@Test
	void passthroughReportsCountsThatArriveOnlyInMessageDelta() {
		assertGatewayDeltaUsage(lastOfPassthrough(frames(
				"\"input_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0",
				GATEWAY_DELTA_USAGE)));
	}

	@Test
	void passthroughReportsDeltaCountsWhenMessageStartHasNoUsage() {
		assertPartialDeltaUsageWithoutStartUsage(lastOfPassthrough(frames(null, PARTIAL_DELTA_USAGE)));
	}

	@Test
	void passthroughReportsZeroInputWhenMessageDeltaReplacesEstimate() {
		ChatResponse last = lastOfPassthrough(frames("\"input_tokens\":5000,\"output_tokens\":1",
				"\"input_tokens\":0,\"cache_read_input_tokens\":5000,\"output_tokens\":42"));
		assertThat(last.getMetadata().getUsage().getPromptTokens()).isZero();
		AnthropicApi.Usage nativeUsage = (AnthropicApi.Usage) last.getMetadata().getUsage().getNativeUsage();
		assertThat(nativeUsage.inputTokens()).isZero();
		assertThat(nativeUsage.cacheReadInputTokens()).isEqualTo(5000);
	}

	@Test
	void passthroughKeepsMessageStartCountsAbsentFromMessageDelta() {
		ChatResponse last = lastOfPassthrough(frames(
				"\"input_tokens\":9,\"cache_creation_input_tokens\":300,\"cache_read_input_tokens\":5000,\"output_tokens\":1",
				"\"output_tokens\":42,\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\""));
		Usage usage = last.getMetadata().getUsage();
		assertThat(usage.getPromptTokens()).isEqualTo(9);
		assertThat(usage.getCompletionTokens()).isEqualTo(42);
		AnthropicApi.Usage nativeUsage = (AnthropicApi.Usage) usage.getNativeUsage();
		assertThat(nativeUsage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(nativeUsage.cacheReadInputTokens()).isEqualTo(5000);
		assertThat(nativeUsage.price()).isEqualTo("0.0123");
		assertThat(nativeUsage.priceWithDiscount()).isEqualTo("0.0045");
	}

	// --- stream ---

	@Test
	void streamReportsCountsThatArriveOnlyInMessageDelta() {
		assertGatewayDeltaUsage(lastOfStream(frames(
				"\"input_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0",
				GATEWAY_DELTA_USAGE)));
	}

	@Test
	void streamReportsDeltaCountsWhenMessageStartHasNoUsage() {
		assertPartialDeltaUsageWithoutStartUsage(lastOfStream(frames(null, PARTIAL_DELTA_USAGE)));
	}

	@Test
	void streamReportsZeroInputWhenMessageDeltaReplacesEstimate() {
		ChatResponse last = lastOfStream(frames("\"input_tokens\":5000,\"output_tokens\":1",
				"\"input_tokens\":0,\"cache_read_input_tokens\":5000,\"output_tokens\":42"));
		assertThat(last.getMetadata().getUsage().getPromptTokens()).isZero();
		AnthropicApi.Usage nativeUsage = (AnthropicApi.Usage) last.getMetadata().getUsage().getNativeUsage();
		assertThat(nativeUsage.inputTokens()).isZero();
		assertThat(nativeUsage.cacheReadInputTokens()).isEqualTo(5000);
	}

	// --- streamRaw ---

	@Test
	void streamRawReportsCountsThatArriveOnlyInMessageDelta() {
		assertGatewayDeltaUsage(lastOfStreamRaw(frames(
				"\"input_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":0",
				GATEWAY_DELTA_USAGE)));
	}

}
