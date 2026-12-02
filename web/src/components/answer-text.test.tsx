import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(cleanup);

import { AnswerText } from "./answer-text";

const cite = {
  n: 1,
  document_id: "d1",
  filename: "policy.pdf",
  page: 6,
  quote: "up to 2%",
};

describe("AnswerText", () => {
  it("renders verified citations as chips that open the page", () => {
    const onCite = vi.fn();
    render(
      <AnswerText
        text="Capped at 2% [1]."
        citations={[cite]}
        onCite={onCite}
      />,
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Open policy.pdf at page 6" }),
    );
    expect(onCite).toHaveBeenCalledWith(cite);
  });

  it("hides markers for citations the server dropped", () => {
    render(
      <AnswerText text="Claim [2]." citations={[cite]} onCite={() => {}} />,
    );
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("AnswerText with repeated sources", () => {
  it("maps the k-th [n] marker to the k-th quote from source n", () => {
    const a = { ...cite, quote: "room rent 2%", page: 19 };
    const b = { ...cite, quote: "ICU 5%", page: 19 };
    const onCite = vi.fn();
    render(
      <AnswerText
        text="Room [1]. ICU [1]."
        citations={[a, b]}
        onCite={onCite}
      />,
    );
    const [first, second] = screen.getAllByRole("button");
    fireEvent.click(first);
    fireEvent.click(second);
    expect(onCite.mock.calls.map((c) => c[0].quote)).toEqual([
      "room rent 2%",
      "ICU 5%",
    ]);
  });
});
