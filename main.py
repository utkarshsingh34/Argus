"""CLI entrypoint for the research pipeline."""
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

from pipeline.orchestrator import run_pipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py \"your query here\"")
        sys.exit(1)

    query = sys.argv[1]
    print(f"\n{'='*60}")
    print(f"Research Query: {query}")
    print(f"{'='*60}\n")

    start = time.time()
    state = run_pipeline(query)
    elapsed = time.time() - start

    if state.get("error"):
        print(f"\nPIPELINE ERROR: {state['error']}")

    report = state.get("report")
    if report:
        print(f"\n{'='*60}")
        print(f"REPORT: {report.get('title', 'N/A')}")
        print(f"{'='*60}")
        print(f"\nSummary: {report.get('summary', 'N/A')}")
        print(f"Confidence: {report.get('confidence', 0.0)}")

        for section in report.get("sections", []):
            print(f"\n--- {section.get('heading', 'N/A')} ---")
            print(section.get("content", ""))

        sources = report.get("sources", [])
        if sources:
            print(f"\n{'='*60}")
            print("SOURCES:")
            for src in sources:
                print(f"  [{src.get('index', '?')}] {src.get('title', 'N/A')}")
                print(f"      {src.get('url', 'N/A')}")

    print(f"\nTotal elapsed time: {elapsed:.1f}s")

    if state.get("error"):
        sys.exit(1)


if __name__ == "__main__":
    main()
