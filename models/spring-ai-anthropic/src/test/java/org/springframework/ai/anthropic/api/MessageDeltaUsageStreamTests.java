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

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import reactor.core.publisher.Flux;

import org.springframework.ai.anthropic.api.AnthropicApi.ChatCompletionResponse;
import org.springframework.ai.anthropic.api.AnthropicApi.MessageDeltaEvent.MessageDeltaUsage;
import org.springframework.ai.anthropic.api.AnthropicApi.StreamEvent;
import org.springframework.ai.anthropic.api.AnthropicApi.Usage;
import org.springframework.ai.model.ModelOptionsUtils;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Pins how the counts of the terminal {@code message_delta} usage combine with the
 * {@code message_start} usage: the delta counts are cumulative totals, a count present in
 * the delta replaces the start value (zero included), an absent count keeps the start
 * value, and the two are never added. The gateway price fields come from the delta as
 * before.
 */
class MessageDeltaUsageStreamTests {

	private static final String STOP = "{\"type\":\"message_stop\"}";

	private static String start(String usageJson) {
		return """
				{"type":"message_start","message":{"id":"msg-1","type":"message","role":"assistant",
				"model":"test-model","content":[],"usage":{%s}}}
				""".formatted(usageJson);
	}

	private static String delta(String usageJson) {
		return """
				{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{%s}}
				""".formatted(usageJson);
	}

	private static List<ChatCompletionResponse> parse(String... frames) {
		var api = AnthropicApi.builder().apiKey("test").build();
		return api.parseChatCompletionStream(Flux.just(frames)).collectList().block();
	}

	/** Usage of the MESSAGE_STOP response, i.e. what callers record. */
	private static Usage finalUsage(String... frames) {
		List<ChatCompletionResponse> responses = parse(frames);
		ChatCompletionResponse last = responses.get(responses.size() - 1);
		assertThat(last.type()).isEqualTo("MESSAGE_STOP");
		return last.usage();
	}

	private static Usage deltaUsage(String... frames) {
		return parse(frames).stream()
			.filter(r -> "MESSAGE_DELTA".equals(r.type()))
			.reduce((a, b) -> b)
			.orElseThrow()
			.usage();
	}

	// --- input_tokens ---

	@Test
	void inputTokensReportedOnlyInMessageDeltaReplaceZeroFromMessageStart() {
		Usage usage = finalUsage(start("\"input_tokens\":0,\"output_tokens\":0"),
				delta("\"input_tokens\":1234,\"output_tokens\":15"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.outputTokens()).isEqualTo(15);
	}

	@Test
	void inputTokensInMessageDeltaReplaceEstimateFromMessageStart() {
		Usage usage = finalUsage(start("\"input_tokens\":900,\"output_tokens\":1"),
				delta("\"input_tokens\":1234,\"output_tokens\":15"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
	}

	@Test
	void inputTokensInBothFramesAreNotAddedTogether() {
		Usage usage = finalUsage(start("\"input_tokens\":100,\"output_tokens\":1"),
				delta("\"input_tokens\":100,\"output_tokens\":15"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(100);
	}

	@Test
	void explicitZeroInputTokensInMessageDeltaReplaceStartCount() {
		Usage usage = finalUsage(start("\"input_tokens\":900,\"output_tokens\":1"),
				delta("\"input_tokens\":0,\"output_tokens\":15"), STOP);
		assertThat(usage.inputTokens()).isZero();
	}

	@Test
	void inputTokensAbsentFromMessageDeltaKeepStartCount() {
		Usage usage = finalUsage(start("\"input_tokens\":100,\"output_tokens\":1"), delta("\"output_tokens\":15"),
				STOP);
		assertThat(usage.inputTokens()).isEqualTo(100);
		assertThat(usage.outputTokens()).isEqualTo(15);
	}

	@Test
	void nullInputTokensInMessageDeltaKeepStartCount() {
		Usage usage = finalUsage(start("\"input_tokens\":100,\"output_tokens\":1"),
				delta("\"input_tokens\":null,\"output_tokens\":15"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(100);
	}

	// --- cache_creation_input_tokens ---

	@Test
	void cacheWritesReportedOnlyInMessageDeltaReplaceZeroFromMessageStart() {
		Usage usage = finalUsage(start("\"input_tokens\":10,\"cache_creation_input_tokens\":0,\"output_tokens\":0"),
				delta("\"cache_creation_input_tokens\":2048,\"output_tokens\":15"), STOP);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(2048);
	}

	@Test
	void cacheWritesReportedOnlyInMessageDeltaWhenStartHasNone() {
		Usage usage = finalUsage(start("\"input_tokens\":10,\"output_tokens\":0"),
				delta("\"cache_creation_input_tokens\":2048,\"output_tokens\":15"), STOP);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(2048);
	}

	@Test
	void cacheWritesInBothFramesAreNotAddedTogether() {
		Usage usage = finalUsage(start("\"input_tokens\":10,\"cache_creation_input_tokens\":2048,\"output_tokens\":0"),
				delta("\"cache_creation_input_tokens\":2048,\"output_tokens\":15"), STOP);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(2048);
	}

	@Test
	void explicitZeroCacheWritesInMessageDeltaReplaceStartCount() {
		Usage usage = finalUsage(start("\"input_tokens\":10,\"cache_creation_input_tokens\":2048,\"output_tokens\":0"),
				delta("\"cache_creation_input_tokens\":0,\"output_tokens\":15"), STOP);
		assertThat(usage.cacheCreationInputTokens()).isZero();
	}

	@Test
	void cacheWritesAbsentFromMessageDeltaKeepStartCount() {
		Usage usage = finalUsage(start("\"input_tokens\":10,\"cache_creation_input_tokens\":2048,\"output_tokens\":0"),
				delta("\"output_tokens\":15"), STOP);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(2048);
	}

	// --- combinations, independence of the fields ---

	@Test
	void gatewayStreamWithAllCountsOnlyInMessageDeltaKeepsAllOfThem() {
		Usage usage = finalUsage(
				start("\"input_tokens\":0,\"cache_creation_input_tokens\":0,"
						+ "\"cache_read_input_tokens\":0,\"output_tokens\":0"),
				delta("\"input_tokens\":1234,\"cache_creation_input_tokens\":300,"
						+ "\"cache_read_input_tokens\":5000,\"output_tokens\":42,"
						+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\""),
				STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(usage.cacheReadInputTokens()).isEqualTo(5000);
		assertThat(usage.outputTokens()).isEqualTo(42);
		assertThat(usage.price()).isEqualTo("0.0123");
		assertThat(usage.priceWithDiscount()).isEqualTo("0.0045");
	}

	@Test
	void messageDeltaResponseItselfCarriesTheMergedCounts() {
		Usage usage = deltaUsage(start("\"input_tokens\":0,\"output_tokens\":0"),
				delta("\"input_tokens\":1234,\"cache_creation_input_tokens\":300,\"output_tokens\":42"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(usage.outputTokens()).isEqualTo(42);
	}

	@Test
	void eachCountIsReplacedOrKeptIndependently() {
		// delta carries input only: both cache counts keep their start values
		Usage onlyInput = finalUsage(
				start("\"input_tokens\":0,\"cache_creation_input_tokens\":300,"
						+ "\"cache_read_input_tokens\":5000,\"output_tokens\":0"),
				delta("\"input_tokens\":1234,\"output_tokens\":42"), STOP);
		assertThat(onlyInput.inputTokens()).isEqualTo(1234);
		assertThat(onlyInput.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(onlyInput.cacheReadInputTokens()).isEqualTo(5000);

		// delta carries cache writes only: input and cache reads keep their start values
		Usage onlyCacheWrites = finalUsage(
				start("\"input_tokens\":77,\"cache_creation_input_tokens\":0,"
						+ "\"cache_read_input_tokens\":5000,\"output_tokens\":0"),
				delta("\"cache_creation_input_tokens\":300,\"output_tokens\":42"), STOP);
		assertThat(onlyCacheWrites.inputTokens()).isEqualTo(77);
		assertThat(onlyCacheWrites.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(onlyCacheWrites.cacheReadInputTokens()).isEqualTo(5000);

		// delta carries cache reads only: input and cache writes keep their start values
		Usage onlyCacheReads = finalUsage(
				start("\"input_tokens\":77,\"cache_creation_input_tokens\":300,"
						+ "\"cache_read_input_tokens\":0,\"output_tokens\":0"),
				delta("\"cache_read_input_tokens\":5000,\"output_tokens\":42"), STOP);
		assertThat(onlyCacheReads.inputTokens()).isEqualTo(77);
		assertThat(onlyCacheReads.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(onlyCacheReads.cacheReadInputTokens()).isEqualTo(5000);
	}

	@Test
	void fullyCachedPromptEndsWithZeroInputAndKeepsCacheReads() {
		// native gateway shape: message_start carries an estimate, the final frame
		// reports the prompt as fully read from the cache
		Usage usage = finalUsage(start("\"input_tokens\":5000,\"output_tokens\":1"),
				delta("\"input_tokens\":0,\"cache_creation_input_tokens\":0,"
						+ "\"cache_read_input_tokens\":5000,\"output_tokens\":42"),
				STOP);
		assertThat(usage.inputTokens()).isZero();
		assertThat(usage.cacheCreationInputTokens()).isZero();
		assertThat(usage.cacheReadInputTokens()).isEqualTo(5000);
	}

	// --- message_start without a usage object ---

	private static final String START_WITHOUT_USAGE = """
			{"type":"message_start","message":{"id":"msg-1","type":"message","role":"assistant",
			"model":"test-model","content":[]}}
			""";

	@Test
	void messageStartWithoutUsageTakesInputCountFromMessageDelta() {
		Usage usage = finalUsage(START_WITHOUT_USAGE, delta("\"input_tokens\":1234,\"output_tokens\":42"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.outputTokens()).isEqualTo(42);
		assertThat(usage.cacheCreationInputTokens()).isNull();
		assertThat(usage.cacheReadInputTokens()).isNull();
	}

	@Test
	void messageStartWithoutUsageTakesCacheCountsAndPricesFromMessageDelta() {
		Usage usage = finalUsage(START_WITHOUT_USAGE,
				delta("\"cache_creation_input_tokens\":300,\"cache_read_input_tokens\":5000,\"output_tokens\":42,"
						+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\""),
				STOP);
		assertThat(usage.inputTokens()).isNull();
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(usage.cacheReadInputTokens()).isEqualTo(5000);
		assertThat(usage.outputTokens()).isEqualTo(42);
		assertThat(usage.price()).isEqualTo("0.0123");
		assertThat(usage.priceWithDiscount()).isEqualTo("0.0045");
	}

	@Test
	void messageStartWithoutUsageAndMessageDeltaWithOnlyOutputTokensCompletes() {
		List<ChatCompletionResponse> responses = parse(START_WITHOUT_USAGE, delta("\"output_tokens\":42"), STOP);
		assertThat(responses).extracting(ChatCompletionResponse::type).contains("MESSAGE_DELTA", "MESSAGE_STOP");
		Usage usage = responses.get(responses.size() - 1).usage();
		assertThat(usage.outputTokens()).isEqualTo(42);
		assertThat(usage.inputTokens()).isNull();
		assertThat(usage.cacheCreationInputTokens()).isNull();
		assertThat(usage.cacheReadInputTokens()).isNull();
	}

	@Test
	void secondMessageDeltaReplacesFirstInsteadOfAdding() {
		Usage usage = finalUsage(start("\"input_tokens\":0,\"output_tokens\":0"),
				delta("\"input_tokens\":1000,\"cache_creation_input_tokens\":100,\"output_tokens\":10"),
				delta("\"input_tokens\":1234,\"cache_creation_input_tokens\":300,\"output_tokens\":42"), STOP);
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(usage.outputTokens()).isEqualTo(42);
	}

	// --- gateway price fields ---

	@Test
	void gatewayPriceFieldsComeFromMessageDeltaAlongsideNewCounts() {
		Usage usage = finalUsage(start("\"input_tokens\":0,\"output_tokens\":0"),
				delta("\"input_tokens\":1234,\"cache_creation_input_tokens\":300,\"output_tokens\":42,"
						+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\""),
				STOP);
		assertThat(usage.price()).isEqualTo("0.0123");
		assertThat(usage.priceWithDiscount()).isEqualTo("0.0045");
	}

	@Test
	void gatewayPriceFieldsUnchangedWhenMessageDeltaHasNoInputCounts() {
		Usage usage = finalUsage(start("\"input_tokens\":100,\"output_tokens\":0"),
				delta("\"output_tokens\":42,\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\""), STOP);
		assertThat(usage.inputTokens()).isEqualTo(100);
		assertThat(usage.price()).isEqualTo("0.0123");
		assertThat(usage.priceWithDiscount()).isEqualTo("0.0045");
	}

	// --- JSON (de)serialisation of MessageDeltaUsage ---

	@Test
	void messageDeltaUsageDeserialisesNewFields() {
		StreamEvent event = ModelOptionsUtils.jsonToObject(
				delta("\"input_tokens\":1234,\"cache_creation_input_tokens\":300,"
						+ "\"cache_read_input_tokens\":5000,\"output_tokens\":42,"
						+ "\"price\":\"0.0123\",\"price_with_discount\":\"0.0045\",\"unknown_field\":1"),
				StreamEvent.class);
		assertThat(event).isInstanceOf(AnthropicApi.MessageDeltaEvent.class);
		MessageDeltaUsage usage = ((AnthropicApi.MessageDeltaEvent) event).usage();
		assertThat(usage.inputTokens()).isEqualTo(1234);
		assertThat(usage.cacheCreationInputTokens()).isEqualTo(300);
		assertThat(usage.cacheReadInputTokens()).isEqualTo(5000);
		assertThat(usage.outputTokens()).isEqualTo(42);
		assertThat(usage.price()).isEqualTo("0.0123");
		assertThat(usage.priceWithDiscount()).isEqualTo("0.0045");
	}

	@Test
	void messageDeltaUsageWithoutNewFieldsDeserialisesThemAsNull() {
		StreamEvent event = ModelOptionsUtils.jsonToObject(delta("\"output_tokens\":42"), StreamEvent.class);
		MessageDeltaUsage usage = ((AnthropicApi.MessageDeltaEvent) event).usage();
		assertThat(usage.inputTokens()).isNull();
		assertThat(usage.cacheCreationInputTokens()).isNull();
		assertThat(usage.cacheReadInputTokens()).isNull();
		assertThat(usage.outputTokens()).isEqualTo(42);
	}

	@Test
	void messageDeltaUsageSerialisesNewFieldsUnderSnakeCaseNamesAndOmitsNulls() {
		Map<String, Object> full = ModelOptionsUtils
			.objectToMap(new MessageDeltaUsage(42, "0.0123", "0.0045", 5000, 1234, 300));
		assertThat(full).containsEntry("input_tokens", 1234)
			.containsEntry("cache_creation_input_tokens", 300)
			.containsEntry("cache_read_input_tokens", 5000)
			.containsEntry("output_tokens", 42);

		Map<String, Object> sparse = ModelOptionsUtils.objectToMap(new MessageDeltaUsage(42));
		assertThat(sparse).containsOnlyKeys("output_tokens");
	}

	@Test
	void shorterConstructorsLeaveNewFieldsNull() {
		for (MessageDeltaUsage usage : List.of(new MessageDeltaUsage(42), new MessageDeltaUsage(42, "1", "2"),
				new MessageDeltaUsage(42, "1", "2", 5000))) {
			assertThat(usage.inputTokens()).isNull();
			assertThat(usage.cacheCreationInputTokens()).isNull();
			assertThat(usage.outputTokens()).isEqualTo(42);
		}
		assertThat(new MessageDeltaUsage(42, "1", "2", 5000).cacheReadInputTokens()).isEqualTo(5000);
	}

}
