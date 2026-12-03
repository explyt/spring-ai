/*
 * Copyright 2023-2024 the original author or authors.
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

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.function.Predicate;

import org.springframework.ai.openai.api.OpenAiApi.ChatCompletion;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletion.Choice;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionChunk;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionChunk.ChunkChoice;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionFinishReason;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage.ChatCompletionFunction;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage.Role;
import org.springframework.ai.openai.api.OpenAiApi.ChatCompletionMessage.ToolCall;
import org.springframework.ai.openai.api.OpenAiApi.LogProbs;
import org.springframework.ai.openai.api.OpenAiApi.Usage;
import org.springframework.util.CollectionUtils;
import org.springframework.util.StringUtils;

/**
 * Helper class to support Streaming function calling.
 *
 * It can merge the streamed ChatCompletionChunk in case of function calling message.
 *
 * @author Christian Tzolov
 * @author Thomas Vitale
 * @author Alexandros Pappas
 * @since 0.8.1
 */
public class OpenAiStreamFunctionCallingHelper {

	/**
	 * Merge the previous and current ChatCompletionChunk into a single one.
	 * @param previous the previous ChatCompletionChunk
	 * @param current the current ChatCompletionChunk
	 * @return the merged ChatCompletionChunk
	 */
	public ChatCompletionChunk merge(ChatCompletionChunk previous, ChatCompletionChunk current) {

		if (previous == null) {
			return current;
		}

		if (current == null) {
			return previous;
		}

		String id = (current.id() != null ? current.id() : previous.id());
		Long created = (current.created() != null ? current.created() : previous.created());
		String model = (current.model() != null ? current.model() : previous.model());
		String serviceTier = (current.serviceTier() != null ? current.serviceTier() : previous.serviceTier());
		String systemFingerprint = (current.systemFingerprint() != null ? current.systemFingerprint()
				: previous.systemFingerprint());
		String object = (current.object() != null ? current.object() : previous.object());
		Usage usage = (current.usage() != null ? current.usage() : previous.usage());

		ChunkChoice previousChoice0 = (CollectionUtils.isEmpty(previous.choices()) ? null : previous.choices().get(0));
		ChunkChoice currentChoice0 = (CollectionUtils.isEmpty(current.choices()) ? null : current.choices().get(0));

		ChunkChoice choice = merge(previousChoice0, currentChoice0);
		List<ChunkChoice> chunkChoices = choice == null ? List.of() : List.of(choice);
		return new ChatCompletionChunk(id, chunkChoices, created, model, serviceTier, systemFingerprint, object, usage);
	}

	private ChunkChoice merge(ChunkChoice previous, ChunkChoice current) {
		if (previous == null) {
			return current;
		}

		if (current == null) {
			return previous;
		}

		ChatCompletionFinishReason finishReason = (current.finishReason() != null ? current.finishReason()
				: previous.finishReason());
		Integer index = (current.index() != null ? current.index() : previous.index());

		ChatCompletionMessage message = merge(previous.delta(), current.delta());

		LogProbs logprobs = (current.logprobs() != null ? current.logprobs() : previous.logprobs());
		return new ChunkChoice(finishReason, index, message, logprobs);
	}

	private ChatCompletionMessage merge(ChatCompletionMessage previous, ChatCompletionMessage current) {
		String content = (current.content() != null ? current.content()
				: "" + ((previous.content() != null) ? previous.content() : ""));
		String reasoningContent = (current.getReasoningContent() != null ? current.getReasoningContent()
				: "" + ((previous.getReasoningContent() != null) ? previous.getReasoningContent() : ""));
		Role role = (current.role() != null ? current.role() : previous.role());
		role = (role != null ? role : Role.ASSISTANT); // default to ASSISTANT (if null
		String name = (current.name() != null ? current.name() : previous.name());
		String toolCallId = (current.toolCallId() != null ? current.toolCallId() : previous.toolCallId());
		String refusal = (current.refusal() != null ? current.refusal() : previous.refusal());
		ChatCompletionMessage.AudioOutput audioOutput = (current.audioOutput() != null ? current.audioOutput()
				: previous.audioOutput());
		List<ChatCompletionMessage.Annotation> annotations = (current.annotations() != null ? current.annotations()
				: previous.annotations());

		var toolCalls = new AccumulatedCalls(previous.toolCalls());
		if (!CollectionUtils.isEmpty(current.toolCalls())) {
			if (current.toolCalls().size() > 1) {
				if (!mergeBatch(toolCalls, current.toolCalls(), true)) {
					// No explicit owner. Use the old rule for the WHOLE delta: earlier
					// fragments in it may already have taken a different route.
					toolCalls = new AccumulatedCalls(previous.toolCalls());
					mergeBatch(toolCalls, current.toolCalls(), false);
				}
			}
			else {
				mergeSingleToolCall(toolCalls, current.toolCalls().get(0));
			}
		}
		else if (!toolCalls.isEmpty() && toolCalls.get(toolCalls.size() - 1) == null) {
			toolCalls.remove(toolCalls.size() - 1);
		}
		return new ChatCompletionMessage(content, role, name, toolCallId, toolCalls, refusal, audioOutput, annotations,
				reasoningContent, reasoningContent);
	}

	private void mergeSingleToolCall(AccumulatedCalls calls, ToolCall fragment) {
		int last = calls.size() - 1;
		if (last >= 0 && calls.get(last) == null) {
			calls.remove(last);
			last = -1;
		}
		if (StringUtils.hasText(fragment.id()) || last < 0) {
			calls.add(fragment);
			return;
		}
		// A single continuation historically went to the last call. Redirect it only
		// when its explicit index identifies an owner; otherwise keep that fallback.
		int target = last;
		if (fragment.index() != null && !fragment.index().equals(calls.routingIndex(calls.get(last)))) {
			int indexed = calls.uniqueOwner(fragment.index());
			if (indexed >= 0) {
				target = indexed;
			}
		}
		ToolCall owner = calls.get(target);
		Integer index = calls.routingIndex(owner);
		ToolCall merged = (target != last && fragment.function() == null)
				? new ToolCall(owner.id(), fragment.type() != null ? fragment.type() : owner.type(), owner.function())
				: merge(owner, fragment);
		calls.replace(target, merged, index);
	}

	/**
	 * The single-fragment merge returns a call with a null index. Keep its known
	 * routing index on the accumulator, not on the wire object or the shared helper.
	 * Key by object identity: list position and call ID are not reliable indexes.
	 */
	private static final class AccumulatedCalls extends ArrayList<ToolCall> {

		private transient IdentityHashMap<ToolCall, Integer> hiddenIndexes;

		AccumulatedCalls(List<ToolCall> previous) {
			if (previous != null) {
				addAll(previous);
				if (previous instanceof AccumulatedCalls accumulated && accumulated.hiddenIndexes != null) {
					this.hiddenIndexes = new IdentityHashMap<>(accumulated.hiddenIndexes);
				}
			}
		}

		Integer routingIndex(ToolCall call) {
			return call.index() != null || this.hiddenIndexes == null ? call.index() : this.hiddenIndexes.get(call);
		}

		// A missing index or a reused index is not evidence that the old owner was wrong.
		int uniqueOwner(Integer index) {
			int target = -1;
			for (int i = 0; i < size(); i++) {
				ToolCall call = get(i);
				Integer known = call == null ? null : routingIndex(call);
				if (known == null) {
					return -1;
				}
				if (index.equals(known)) {
					if (target >= 0) {
						return -1;
					}
					target = i;
				}
			}
			return target;
		}

		void replace(int position, ToolCall merged, Integer index) {
			ToolCall previous = set(position, merged);
			if (this.hiddenIndexes != null) {
				this.hiddenIndexes.remove(previous);
			}
			if (merged.index() == null && index != null) {
				if (this.hiddenIndexes == null) {
					this.hiddenIndexes = new IdentityHashMap<>();
				}
				this.hiddenIndexes.put(merged, index);
			}
		}

	}

	private boolean mergeBatch(AccumulatedCalls calls, List<ToolCall> fragments, boolean useKnownIndexes) {
		calls.removeIf(call -> call == null);
		for (ToolCall fragment : fragments) {
			if (fragment != null && !mergeBatchedToolCallFragment(calls, fragment, useKnownIndexes)) {
				return false;
			}
		}
		return true;
	}

	private boolean mergeBatchedToolCallFragment(AccumulatedCalls toolCalls, ToolCall current,
			boolean useKnownIndexes) {
		int target = -1;
		// Check on both passes: replaying a mixed batch must not attach an orphan
		// to a call just because its public index was dropped by a single merge.
		if (current.index() != null && !StringUtils.hasText(current.id())
				&& toolCalls.stream().noneMatch(call -> {
					Integer index = toolCalls.routingIndex(call);
					return index == null || current.index().equals(index);
				})) {
			throw cannotAttribute(current);
		}
		if (current.index() == null) {
			// No index: the id-based rule of the single-fragment merge.
			if (!StringUtils.hasText(current.id()) && !toolCalls.isEmpty()) {
				target = toolCalls.size() - 1;
			}
		}
		else if (StringUtils.hasText(current.id())) {
			int sameId = lastIndexWhere(toolCalls, toolCall -> current.id().equals(toolCall.id()));
			if (sameId >= 0) {
				ToolCall owner = toolCalls.get(sameId);
				Integer index = useKnownIndexes ? toolCalls.routingIndex(owner) : owner.index();
				if (index == null) {
					if (useKnownIndexes) {
						return false;
					}
					throw cannotAttribute(current);
				}
				if (current.index().equals(index)) {
					target = sameId;
				}
				else if (useKnownIndexes && owner.index() == null && lastIndexWhere(toolCalls,
						call -> current.id().equals(call.id()) && current.index().equals(toolCalls.routingIndex(call))) >= 0) {
					// A repeated ID already names two calls. Do not invent a third call
					// on evidence that was insufficient under the legacy rule.
					return false;
				}
			}
		}
		else if (useKnownIndexes) {
			target = toolCalls.uniqueOwner(current.index());
			if (target < 0) {
				return false;
			}
		}
		else {
			Predicate<ToolCall> candidate = call -> call.index() == null || current.index().equals(call.index());
			target = lastIndexWhere(toolCalls, candidate);
			if (target < 0 || (toolCalls.get(target).index() == null
					&& toolCalls.stream().filter(candidate).count() > 1)) {
				throw cannotAttribute(current);
			}
		}

		if (target >= 0) {
			ToolCall owner = toolCalls.get(target);
			toolCalls.replace(target, mergeKeepingIndex(owner, withFunction(current)), toolCalls.routingIndex(owner));
		}
		else {
			toolCalls.add(withFunction(current));
		}
		return true;
	}

	private static IllegalStateException cannotAttribute(ToolCall fragment) {
		return new IllegalStateException("Cannot attribute a streamed tool call fragment (index " + fragment.index()
				+ ", id " + fragment.id() + ") to a single tool call!");
	}

	private static int lastIndexWhere(List<ToolCall> toolCalls, Predicate<ToolCall> predicate) {
		for (int i = toolCalls.size() - 1; i >= 0; i--) {
			if (predicate.test(toolCalls.get(i))) {
				return i;
			}
		}
		return -1;
	}

	/**
	 * A continuation fragment may omit {@code function} (e.g. carry only the type); an
	 * empty function keeps the accumulated name and arguments intact.
	 */
	private static ToolCall withFunction(ToolCall toolCall) {
		return (toolCall.function() != null ? toolCall : new ToolCall(toolCall.index(), toolCall.id(), toolCall.type(),
				new ChatCompletionFunction(null, null)));
	}

	/**
	 * Same as {@link #merge(ToolCall, ToolCall)}, but keeps the first seen {@code index}
	 * so that later fragments of a batch can still be routed to this tool call.
	 */
	private ToolCall mergeKeepingIndex(ToolCall previous, ToolCall current) {
		ToolCall merged = merge(previous, current);
		Integer index = (previous.index() != null ? previous.index() : current.index());
		return new ToolCall(index, merged.id(), merged.type(), merged.function());
	}

	private ToolCall merge(ToolCall previous, ToolCall current) {
		if (previous == null) {
			return current;
		}
		String id = (StringUtils.hasText(current.id()) ? current.id() : previous.id());
		String type = (current.type() != null ? current.type() : previous.type());
		ChatCompletionFunction function = merge(previous.function(), current.function());
		return new ToolCall(id, type, function);
	}

	private ChatCompletionFunction merge(ChatCompletionFunction previous, ChatCompletionFunction current) {
		if (previous == null) {
			return current;
		}
		if (current == null) {
			return previous;
		}
		String name = (StringUtils.hasText(current.name()) ? current.name() : previous.name());
		StringBuilder arguments = new StringBuilder();
		if (previous.arguments() != null) {
			arguments.append(previous.arguments());
		}
		if (current.arguments() != null) {
			arguments.append(current.arguments());
		}
		return new ChatCompletionFunction(name, arguments.toString());
	}

	/**
	 * @param chatCompletion the ChatCompletionChunk to check
	 * @return true if the ChatCompletionChunk is a streaming tool function call.
	 */
	public boolean isStreamingToolFunctionCall(ChatCompletionChunk chatCompletion) {

		if (chatCompletion == null || CollectionUtils.isEmpty(chatCompletion.choices())) {
			return false;
		}

		var choice = chatCompletion.choices().get(0);
		if (choice == null || choice.delta() == null) {
			return false;
		}
		return !CollectionUtils.isEmpty(choice.delta().toolCalls());
	}

	/**
	 * @param chatCompletion the ChatCompletionChunk to check
	 * @return true if the ChatCompletionChunk is a streaming tool function call and it is
	 * the last one.
	 */
	public boolean isStreamingToolFunctionCallFinish(ChatCompletionChunk chatCompletion) {

		if (chatCompletion == null || CollectionUtils.isEmpty(chatCompletion.choices())) {
			return false;
		}

		var choice = chatCompletion.choices().get(0);
		if (choice == null || choice.delta() == null) {
			return false;
		}
		return choice.finishReason() == ChatCompletionFinishReason.TOOL_CALLS;
	}

	/**
	 * Convert the ChatCompletionChunk into a ChatCompletion. The Usage is set to null.
	 * @param chunk the ChatCompletionChunk to convert
	 * @return the ChatCompletion
	 */
	public ChatCompletion chunkToChatCompletion(ChatCompletionChunk chunk) {
		List<Choice> choices = chunk.choices()
			.stream()
			.map(chunkChoice -> new Choice(chunkChoice.finishReason(), chunkChoice.index(), chunkChoice.delta(),
					chunkChoice.logprobs()))
			.toList();

		return new OpenAiApi.ChatCompletion(chunk.id(), choices, chunk.created(), chunk.model(), chunk.serviceTier(),
				chunk.systemFingerprint(), "chat.completion", null);
	}

}
// ---
