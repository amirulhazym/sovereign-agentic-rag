import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { ChatApp } from "@/components/ChatApp";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

it("lets guests review a suggested question before sending and open signup or the knowledge base", async () => {
  vi.stubEnv("NEXT_PUBLIC_SIGNUP_URL", "https://example.org/register");
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/v1/collections")) {
        return Response.json([
          {
            id: "it_infra_sops",
            name: "IT Infrastructure SOPs",
            description: "NVMe & DR",
            is_seeded: true,
            document_count: 2,
            created_at: "2026-12-19T00:00:00Z",
          },
        ]);
      }
      return Response.json([]);
    }),
  );
  const user = userEvent.setup();
  render(<ChatApp />);
  const signupLink = screen.getByRole("link", { name: /Sign up/i });
  expect(signupLink).toHaveAttribute("href", "https://example.org/register");
  expect(signupLink).toHaveAttribute("target", "_blank");
  expect(signupLink).toHaveAttribute("rel", "noopener noreferrer");
  expect(screen.getByRole("link", { name: /Knowledge base/i })).toHaveAttribute(
    "href",
    "/studio?tab=kb",
  );
  await user.click(await screen.findByRole("button", { name: /Compare specs/i }));
  expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toContain("Compare");
  expect(screen.getByRole("textbox")).toHaveFocus();
});

it("offers release updates when registration has no destination", () => {
  vi.stubEnv("NEXT_PUBLIC_SIGNUP_URL", "");
  vi.stubGlobal("fetch", vi.fn(async () => Response.json([])));
  render(<ChatApp />);
  expect(screen.getByRole("button", { name: /Sign up for updates/i })).toBeInTheDocument();
});
