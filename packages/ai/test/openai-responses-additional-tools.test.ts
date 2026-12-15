import { describe, expect, it } from "bun:test";
import { type } from "@oh-my-pi/omptype";
import { buildParams, streamOpenAIResponses } from "@oh-my-pi/pi-ai/providers/openai-responses";
import type { AssistantMessage, Context, Message, Tool } from "@oh-my-pi/pi-ai/types";
import { sse, textEvents } from "./fixtures/openai-responses-server";
import { assistantMessage, responsesModel, scriptedFetch } from "./helpers/tai4";

const gpt54 = responsesModel({ id: "gpt-5.4" });
const proxied = responsesModel({ id: "gpt-5.4", provider: "proxy", baseUrl: "https://proxy.example/v1" });
const older = responsesModel({ id: "gpt-5.2" });

const tool = (name: string): Tool => ({ name, description: `${name} tool`, parameters: type({ value: "string" }) });
const read = tool("read");
const bash = tool("bash");
const grep = tool("grep");

const user = (text: string): Message => ({ role: "user", content: text, timestamp: 1 });

/** Builds one request and returns its wire tools, input and the reply carrying the request's record. */
function request(messages: Message[], tools: Tool[], model = gpt54, inactiveTools?: Tool[]) {
	const context = { systemPrompt: [], messages, tools, inactiveTools } as Context;
	const built = buildParams(model, context, undefined, undefined);
	const reply: AssistantMessage = assistantMessage(model, [{ type: "text", text: "ok" }], {
		responsesToolControls: built.responsesToolControls,
	});
	const input = built.params.input as unknown as Array<Record<string, unknown>>;
	return {
		tools: (built.params.tools ?? []).map(spec => (spec as { name: string }).name),
		input,
		additional: input
			.map((item, position) => ({ item, position }))
			.filter(({ item }) => item.type === "additional_tools")
			.map(({ item, position }) => ({
				position,
				names: (item.tools as Array<{ name: string }>).map(spec => spec.name),
			})),
		reply,
		built,
	};
}

describe("OpenAI Responses append-only tool declaration (additional_tools)", () => {
	it("keeps top-level tools byte-stable and adds a tool enabled mid-conversation in place", () => {
		const first = request([user("one")], [read, bash]);
		expect(first.tools).toEqual(["read", "bash"]);
		expect(first.additional).toEqual([]);

		const history: Message[] = [user("one"), first.reply, user("two")];
		const second = request(history, [read, bash, grep]);
		expect(JSON.stringify(second.built.params.tools)).toBe(JSON.stringify(first.built.params.tools));
		// The new tool rides an item at the end of the input, after the new user message.
		expect(second.additional).toEqual([{ position: second.input.length - 1, names: ["grep"] }]);
		expect(second.built.responsesToolControls).toEqual({
			messageIndex: 3,
			declared: ["read", "bash"],
			added: ["grep"],
		});

		// The next request replays the item where it was first sent: its input extends the previous one.
		const third = request([...history, second.reply, user("three")], [read, bash, grep]);
		expect(JSON.stringify(third.built.params.tools)).toBe(JSON.stringify(first.built.params.tools));
		expect(JSON.stringify(third.input.slice(0, second.input.length))).toBe(JSON.stringify(second.input));
		expect(third.additional.map(entry => entry.names)).toEqual([["grep"]]);
		expect(third.built.responsesToolControls?.added).toEqual([]);
	});

	it("keeps a withdrawn tool declared so the prefix does not move", () => {
		const first = request([user("one")], [read, bash]);
		const second = request([user("one"), first.reply, user("two")], [read], gpt54, [bash]);
		expect(JSON.stringify(second.built.params.tools)).toBe(JSON.stringify(first.built.params.tools));
		expect(second.additional).toEqual([]);
	});

	it("declares afresh when the recorded history was rewritten", () => {
		const first = request([user("one")], [read, bash]);
		// Compaction dropped the message before the reply: the record no longer sits at its own index.
		const rewritten = request([first.reply, user("two")], [read, grep]);
		expect(rewritten.tools).toEqual(["read", "grep"]);
		expect(rewritten.additional).toEqual([]);
	});

	it.each([
		["a proxy endpoint", proxied],
		["a model before GPT-5.4", older],
	])("changes top-level tools on %s, which do not take additional_tools", (_label, model) => {
		const first = request([user("one")], [read, bash], model);
		expect(first.built.responsesToolControls).toBeUndefined();
		const second = request([user("one"), first.reply, user("two")], [read, bash, grep], model);
		expect(second.tools).toEqual(["read", "bash", "grep"]);
		expect(second.additional).toEqual([]);
	});
});

describe("OpenAI Responses additional_tools rejection", () => {
	it("retries a rejected request redeclaring its tools, and keeps redeclaring for the session", async () => {
		const first = request([user("one")], [read, bash]);
		const history: Message[] = [user("one"), first.reply, user("two")];
		// The validator names only the input position, not the item type.
		const rejection = () =>
			Response.json(
				{ error: { message: "Invalid value at 'input[3].tools[0]'", type: "invalid_request_error" } },
				{
					status: 400,
				},
			);
		const { fetch, bodies } = scriptedFetch(
			rejection,
			() => sse(textEvents("ok", "resp_retry")),
			() => sse(textEvents("ok", "resp_next")),
		);
		const latches: string[] = [];
		const options = {
			fetch,
			apiKey: "test-key",
			providerRetryWait: async () => {},
			providerSessionState: new Map(),
			onProviderLatch: (latch: { name: string }) => latches.push(latch.name),
		};
		const carried = (body: Record<string, unknown>) =>
			(body.input as Array<{ type?: string }>).some(item => item.type === "additional_tools");
		const toolNames = (body: Record<string, unknown>) =>
			(body.tools as Array<{ name: string }>).map(spec => spec.name);

		const reply = await streamOpenAIResponses(
			gpt54,
			{ systemPrompt: [], messages: history, tools: [read, bash, grep] },
			options,
		).result();
		expect(reply.stopReason).toBe("stop");
		await streamOpenAIResponses(
			gpt54,
			{ systemPrompt: [], messages: [...history, reply, user("three")], tools: [read, bash, grep] },
			options,
		).result();

		expect(bodies).toHaveLength(3);
		expect(carried(bodies[0]!)).toBe(true);
		for (const body of bodies.slice(1)) {
			expect(carried(body)).toBe(false);
			expect(toolNames(body)).toEqual(["read", "bash", "grep"]);
		}
		expect(latches).toEqual(["additional-tools"]);
	});
});

describe("OpenAI Responses forced tool_choice over carried tools", () => {
	it("declares as-is for a forced carried tool and returns to the recorded declaration after it", () => {
		const tools = [read, bash, grep];
		const first = request([user("one")], [read, bash]);
		const history: Message[] = [user("one"), first.reply, user("two")];
		const second = request(history, tools);
		const before: Message[] = [...history, second.reply, user("three")];
		const forced = buildParams(
			gpt54,
			{ systemPrompt: [], messages: before, tools },
			{ toolChoice: { type: "function", name: "grep" } },
			undefined,
		);
		expect(forced.responsesToolControls).toBeUndefined();
		expect(forced.params.tool_choice).toMatchObject({ name: "grep" });
		expect((forced.params.tools ?? []).map(spec => (spec as { name: string }).name)).toEqual([
			"read",
			"bash",
			"grep",
		]);

		const forcedReply = assistantMessage(gpt54, [{ type: "text", text: "ok" }]);
		const after = buildParams(
			gpt54,
			{ systemPrompt: [], messages: [...before, forcedReply, user("four")], tools },
			undefined,
			undefined,
		);
		expect(JSON.stringify(after.params.tools)).toBe(JSON.stringify(second.built.params.tools));
	});
});
