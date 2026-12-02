import { describe, expect, it } from "vitest";

import { parseSse } from "./sse";

describe("parseSse", () => {
  it("parses complete events and keeps the partial tail", () => {
    const { events, rest } = parseSse(
      'event: token\ndata: {"text":"Hi"}\n\nevent: final\ndata: {"a"',
    );
    expect(events).toEqual([{ event: "token", data: '{"text":"Hi"}' }]);
    expect(rest).toBe('event: final\ndata: {"a"');
  });

  it("joins multi-line data and handles CRLF", () => {
    const { events } = parseSse("event: x\r\ndata: a\r\ndata: b\r\n\r\n");
    expect(events).toEqual([{ event: "x", data: "a\nb" }]);
  });

  it("defaults the event name to message", () => {
    expect(parseSse("data: 1\n\n").events[0].event).toBe("message");
  });
});
