from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

# To export to a real OTLP collector instead, replace the exporters with:
# from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
# from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
# OTLPSpanExporter(endpoint="http://localhost:4317")

SERVICE_NAME = "diffusion-training"


def setup_otel() -> tuple[trace.Tracer, metrics.Meter]:
    """Initialize OpenTelemetry tracer and meter.

    Uses console exporters for local visibility.
    Swap in OTLP exporters (commented above) for production.

    Returns:
        tracer: for creating spans around training lifecycle events
        meter: for recording metrics (loss, grad norm, throughput)
    """
    # --- Tracing ---
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        BatchSpanProcessor(ConsoleSpanExporter())
    )
    trace.set_tracer_provider(tracer_provider)

    # --- Metrics ---
    # export metrics to console every 60s
    reader = PeriodicExportingMetricReader(
        ConsoleMetricExporter(),
        export_interval_millis=60_000,
    )
    meter_provider = MeterProvider(metric_readers=[reader])
    metrics.set_meter_provider(meter_provider)

    tracer = trace.get_tracer(SERVICE_NAME)
    meter = metrics.get_meter(SERVICE_NAME)

    return tracer, meter
