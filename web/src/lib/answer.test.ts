import { describe, expect, it } from "vitest";

import { norm, splitCitations } from "./answer";

describe("splitCitations", () => {
  it("splits text and markers, including grouped ones", () => {
    expect(splitCitations("Room rent is 2% [1]. ICU 5% [2, 3].")).toEqual([
      { kind: "text", text: "Room rent is 2% " },
      { kind: "cite", n: 1 },
      { kind: "text", text: ". ICU 5% " },
      { kind: "cite", n: 2 },
      { kind: "cite", n: 3 },
      { kind: "text", text: "." },
    ]);
  });

  it("leaves text without citations alone", () => {
    expect(splitCitations("No markers")).toEqual([
      { kind: "text", text: "No markers" },
    ]);
  });
});

describe("norm", () => {
  it("lowercases, strips quotes and collapses whitespace", () => {
    expect(norm("  The Insured’s \n  “Room”  ")).toBe("the insureds room");
  });
});
