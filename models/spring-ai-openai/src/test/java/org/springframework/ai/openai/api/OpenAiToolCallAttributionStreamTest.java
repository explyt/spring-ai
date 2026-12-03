/*
 * Copyright 2023-2026 the original author or authors.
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

package org.springframework.ai.openai.api;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.NullAndEmptySource;
import org.junit.jupiter.params.provider.ValueSource;
import reactor.core.publisher.Flux;

import org.springframework.ai.model.ModelOptionsUtils;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionFinishReason;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage.ChatCompletionFunction;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage.ToolCall;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class OpenAiToolCallAttributionStreamTest {

	private final OpenAiApi api = OpenAiApi.builder().apiKey("test").build();

	// One marker per boundary: S = separate frames; B = last arguments and next name
	// together.
	@ParameterizedTest(name = "{0}: {1}")
	@CsvSource({ "V1, SB", "V2, BB", "V3, SS", "V4, SSSB", "V5, BSBS", "V6, B" })
	void reassemblesVllmCallBoundaries(String fixture, String boundaries) {
		var frames = new ArrayList<String>();
		var expected = new ArrayList<ToolCall>();
		frames.add(frame(open(0)));
		for (int i = 0; i <= boundaries.length(); i++) {
			boolean batched = i < boundaries.length() && boundaries.charAt(i) == 'B';
			frames.add(frame(part(i, "{\"path\": \"")));
			frames.add(frame(part(i, "f" + i + ".txt")));
			frames.add(batched ? frame(part(i, "\"}"), open(i + 1)) : frame(part(i, "\"}")));
			if (i < boundaries.length() && !batched) {
				frames.add(frame(open(i + 1)));
			}
			expected.add(call(batched ? i : null, "chatcmpl-tool-" + i, "read_file", "{\"path\": \"f" + i + ".txt\"}"));
		}
		assertThat(parse(frames)).as(fixture).isEqualTo(expected);
	}

	@Test
	void interleavedSingleContinuationsUseExplicitSparseIndicesNotTheLastCall() {
		var result = parse(
				List.of(frame(call(7, "a", "read", "{")), frame(part(7, "\"p\":")), frame(call(2, "b", "grep", "{")),
						frame(part(2, "\"q\":")), frame(part(7, "1}")), frame(part(2, "2}"))));
		assertThat(result).containsExactly(call(null, "a", "read", "{\"p\":1}"), call(null, "b", "grep", "{\"q\":2}"));
	}

	@ParameterizedTest
	@NullAndEmptySource
	@ValueSource(strings = "{\"q\":1}")
	void typeOnlySingleOnLatestCallPreservesNameAndArguments(String arguments) {
		var result = parse(List.of(frame(call(5, "a", "read", "{}")), frame(call(7, "b", "grep", arguments)),
				frame(new ToolCall(7, null, "function", null))));
		assertThat(result).containsExactly(call(5, "a", "read", "{}"), call(null, "b", "grep", arguments));
	}

	@Test
	void typeOnlySingleWithoutAnOpeningFunctionLeavesItAbsent() {
		var result = parse(
				List.of(frame(new ToolCall(7, "b", "function", null)), frame(new ToolCall(7, null, "function", null))));
		assertThat(result).containsExactly(new ToolCall(null, "b", "function", null));
	}

	@Test
	void redirectedTypeOnlyFragmentKeepsNullArgumentsWithoutTouchingOtherCall() {
		var result = parse(List.of(frame(call(5, "a", "read", null)), frame(call(7, "b", "grep", "{}")),
				frame(new ToolCall(5, null, "function", null))));
		assertThat(result).containsExactly(call(null, "a", "read", null), call(7, "b", "grep", "{}"));
	}

	@Test
	void repeatedIdInBatchDoesNotCreateThirdCallWhenLatestOfTwoHasHiddenIndex() {
		assertThatThrownBy(() -> parse(List.of(frame(call(5, "dup", "read", "{}")), frame(call(7, "dup", "grep", "[")),
				frame(part(7, "]")), frame(call(5, "dup", null, ""), open(9)))))
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Cannot attribute");
	}

	@Test
	void singleFragmentsWithoutIndicesStillContinueLastCallAndRepeatedIdStartsAnother() {
		var result = parse(List.of(frame(call(null, "repeat", "read", "{}")), frame(call(null, "repeat", "grep", "{")),
				frame(part(null, "}"))));
		assertThat(result).containsExactly(call(null, "repeat", "read", "{}"), call(null, "repeat", "grep", "{}"));
	}

	@Test
	void reusedIndexSingleContinuationStillBelongsToLatestOpening() {
		var result = parse(List.of(frame(call(7, "a", "read", "{")), frame(part(7, "}")),
				frame(call(7, "b", "grep", "[")), frame(part(7, "]"))));
		assertThat(result).containsExactly(call(null, "a", "read", "{}"), call(null, "b", "grep", "[]"));
	}

	@Test
	void batchedIdlessFragmentWithNoMatchingOpeningFailsRatherThanReturningAnotherCallsArguments() {
		assertThatThrownBy(() -> parse(List.of(frame(open(5), open(7)), frame(part(5, "{}"), part(99, "[]")))))
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Cannot attribute")
			.hasMessageContaining("index 99");
	}

	@Test
	void rejectsUnownedBatchedIndexWhenTheOnlyOpeningHasAKnownButHiddenIndex() {
		assertThatThrownBy(() -> parse(List.of(frame(call(5, "a", "read", "{")), frame(part(5, "\"p\":")),
				frame(part(9, "1}"), call(7, "b", "grep", "[]")))))
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Cannot attribute");
	}

	@Test
	void rejectsUnownedBatchedIndexAfterRedirectedSingleContinuation() throws IOException {
		try (var resource = getClass().getResourceAsStream("/data/unowned-tool-call-index.jsonl")) {
			assertThat(resource).isNotNull();
			var frames = new String(resource.readAllBytes(), StandardCharsets.UTF_8).lines().toList();
			assertThatThrownBy(() -> parse(frames)).isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("Cannot attribute")
				.hasMessageContaining("index 9");
		}
	}

	@Test
	void genuinelyUnknownOpeningIndexCanStillOwnABatchedFragment() {
		var result = parse(List.of(frame(call(null, "a", "read", "{")), frame(part(null, "\"p\":")),
				frame(part(9, "1}"), call(7, "b", "grep", "[]"))));
		assertThat(result).containsExactly(call(9, "a", "read", "{\"p\":1}"), call(7, "b", "grep", "[]"));
	}

	@Test
	void unownedSingleIndexStillUsesLastCall() {
		var result = parse(List.of(frame(call(0, "a", "read", "{}"), call(1, "b", "grep", "[")), frame(part(9, "]"))));
		assertThat(result).containsExactly(call(0, "a", "read", "{}"), call(null, "b", "grep", "[]"));
	}

	@Test
	void unknownBatchedIndexStillRejectsAfterSingleContinuations() {
		// The known fragment (1) is followed by a fragment for a call that never opened
		// (3).
		assertThatThrownBy(() -> parse(List.of(frame(open(0)), frame(part(0, "{}")), frame(open(1)),
				frame(part(1, "{}")), frame(part(1, ""), part(3, "{}")))))
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Cannot attribute");
	}

	@Test
	void batchedSameIdWithGenuinelyUnknownOpeningIndexIsStillRejected() {
		assertThatThrownBy(
				() -> parse(List.of(frame(call(null, "a", "read", "{")), frame(call(5, "a", null, "}"), open(7)))))
			.isInstanceOf(IllegalStateException.class)
			.hasMessageContaining("Cannot attribute");
	}

	private static ToolCall open(int index) {
		return call(index, "chatcmpl-tool-" + index, "read_file", null);
	}

	private static ToolCall part(Integer index, String arguments) {
		return call(index, null, null, arguments);
	}

	private static ToolCall call(Integer index, String id, String name, String arguments) {
		return new ToolCall(index, id, id == null ? null : "function", new ChatCompletionFunction(name, arguments));
	}

	private static String frame(ToolCall... fragments) {
		return "{\"id\":\"r\",\"model\":\"glm-5.3\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":"
				+ ModelOptionsUtils.toJsonString(fragments) + "}}]}";
	}

	private List<ToolCall> parse(List<String> frames) {
		var wire = Flux.fromIterable(frames)
			.concatWithValues(
					"{\"id\":\"r\",\"model\":\"glm-5.3\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}",
					"[DONE]");
		var chunk = this.api.parseChatCompletionChunks(wire).single().block(Duration.ofSeconds(5));
		assertThat(chunk).isNotNull();
		assertThat(chunk.id()).isEqualTo("r");
		assertThat(chunk.model()).isEqualTo("glm-5.3");
		assertThat(chunk.choices()).hasSize(1);
		var choice = chunk.choices().get(0);
		assertThat(choice.index()).isZero();
		assertThat(choice.finishReason()).isEqualTo(ChatCompletionFinishReason.TOOL_CALLS);
		return choice.delta().toolCalls();
	}

}
