import { describe, expect, it } from "bun:test";
import { type } from "@oh-my-pi/omptype";
import { Agent, type AgentTool } from "@oh-my-pi/pi-agent-core";
import { createMockModel } from "@oh-my-pi/pi-ai/providers/mock";

const model = createMockModel({ responses: [] }).model;

function tool(name: string, describe: () => string): AgentTool {
	return {
		name,
		label: name,
		get description() {
			return describe();
		},
		parameters: type({ "value?": "string" }),
		execute: async () => ({ content: [], details: {} }),
	};
}

describe("Agent.carryWireTools", () => {
	it("keeps declared specs, adds new tools fresh, and keeps withdrawn tools declared as standby", () => {
		let readWording = "read v1";
		const read = tool("read", () => readWording);
		const bash = tool("bash", () => "bash v1");
		const agent = new Agent({ initialState: { model, systemPrompt: ["Test"], tools: [read, bash], messages: [] } });
		agent.commitWireTools();

		// Live wording drifts on a declared tool; a new tool arrives; bash is withdrawn.
		readWording = "read v2";
		agent.setTools([read, tool("find", () => "find v1")]);
		const carried = agent.carryWireTools();

		expect(carried?.tools.map(spec => [spec.name, spec.description])).toEqual([
			["read", "read v1"],
			["find", "find v1"],
		]);
		expect(carried?.standby.map(spec => [spec.name, spec.description])).toEqual([["bash", "bash v1"]]);

		// Re-enabling a withdrawn tool reuses its pinned spec.
		agent.setTools([read, bash]);
		expect(agent.carryWireTools()?.tools.map(spec => spec.description)).toEqual(["read v1", "bash v1"]);
	});

	it("commits a fresh head when none is pinned for the model", () => {
		const agent = new Agent({
			initialState: { model, systemPrompt: ["Test"], tools: [tool("read", () => "read v1")], messages: [] },
		});
		expect(agent.carryWireTools()?.tools.map(spec => spec.description)).toEqual(["read v1"]);
	});
});
