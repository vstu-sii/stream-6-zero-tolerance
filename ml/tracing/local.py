"""Local OpenTelemetry exporter. Public requests only record technical metadata."""
import json
from pathlib import Path
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

ROOT = Path(__file__).resolve().parents[2]

def tracer_for(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    provider = TracerProvider()
    class LocalStream:
        def write(self, text):
            with path.open("a", encoding="utf-8") as file:
                file.write(text)
        def flush(self):
            pass
    path.touch(exist_ok=True)
    stream = LocalStream()
    exporter = ConsoleSpanExporter(out=stream, formatter=lambda span: span.to_json(indent=None) + "\n")
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("lab3.baseline")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Локальный просмотр завершённых OTel span")
    parser.add_argument("file", type=Path)
    for line in parser.parse_args().file.read_text(encoding="utf-8").splitlines():
        print(json.dumps(json.loads(line), indent=2, ensure_ascii=False))

