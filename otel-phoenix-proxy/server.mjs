import http from "node:http"
import nodePath from "node:path"
import { existsSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { createRequire } from "node:module"

const require = createRequire(import.meta.url)
const protobuf = require("protobufjs")

const HOST = process.env.PROXY_HOST || "127.0.0.1"
const PORT = Number(process.env.PROXY_PORT || 6007)
const UPSTREAM = process.env.PHOENIX_UPSTREAM || "http://127.0.0.1:6006"

const protosDir = fileURLToPath(new URL("./protos", import.meta.url))
const root = new protobuf.Root()
root.resolvePath = (origin, target) => {
  const candidates = nodePath.isAbsolute(target)
    ? [target]
    : [nodePath.resolve(protosDir, target)]
  if (origin) candidates.push(nodePath.resolve(nodePath.dirname(origin), target))
  for (const c of candidates) if (existsSync(c)) return c
  return candidates[candidates.length - 1]
}
root.loadSync([protosDir + "/opentelemetry/proto/collector/trace/v1/trace_service.proto"], { keepCase: false })
const ExportTraceServiceRequest = root.lookupType(
  "opentelemetry.proto.collector.trace.v1.ExportTraceServiceRequest",
)

// OTel JS sends bytes fields (trace/span ids) as hex strings and int64 fields
// (nanosecond timestamps) as strings; protobufjs expects Buffer for bytes and
// integer|Long for int64, so convert the known fields before verify/fromObject.
const HEX_FIELDS = new Set(["traceId", "spanId", "parentSpanId"])
const INT64_FIELDS = new Set(["startTimeUnixNano", "endTimeUnixNano", "timeUnixNano"])
const Long = protobuf.util.Long

function fixOtlpJson(value) {
  if (Array.isArray(value)) return value.map(fixOtlpJson)
  if (value && typeof value === "object") {
    const out = {}
    for (const [k, v] of Object.entries(value)) {
      if (typeof v === "string" && HEX_FIELDS.has(k)) out[k] = Buffer.from(v, "hex")
      else if (typeof v === "string" && INT64_FIELDS.has(k)) out[k] = Long.fromString(v)
      else out[k] = fixOtlpJson(v)
    }
    return out
  }
  return value
}

function jsonToProtobuf(json) {
  const fixed = fixOtlpJson(json)
  const err = ExportTraceServiceRequest.verify(fixed)
  if (err) throw new Error("invalid OTLP JSON: " + err)
  const msg = ExportTraceServiceRequest.fromObject(fixed)
  return Buffer.from(ExportTraceServiceRequest.encode(msg).finish())
}

function log(line) {
  console.log(`${new Date().toISOString()} ${line}`)
}

const server = http.createServer((req, res) => {
  const chunks = []
  req.on("data", (c) => chunks.push(c))
  req.on("end", async () => {
    const body = Buffer.concat(chunks)
    const path = req.url.split("?")[0]
    try {
      if (req.method === "POST" && path === "/v1/traces") {
        const ct = (req.headers["content-type"] || "").toLowerCase()
        let outBytes
        let outCt
        if (ct.includes("json")) {
          outBytes = jsonToProtobuf(JSON.parse(body.toString("utf8")))
          outCt = "application/x-protobuf"
        } else if (ct.includes("x-protobuf")) {
          outBytes = body
          outCt = "application/x-protobuf"
        } else {
          log(`415 ${path} unsupported content-type: ${ct || "(none)"}`)
          res.writeHead(415)
          res.end("unsupported content type")
          return
        }
        const up = await fetch(`${UPSTREAM}/v1/traces`, {
          method: "POST",
          headers: { "content-type": outCt },
          body: outBytes,
        })
        const respBody = Buffer.from(await up.arrayBuffer())
        log(`${req.method} ${path} in=${body.length}B(${ct}) -> upstream ${up.status} out=${respBody.length}B`)
        res.writeHead(up.status, { "content-type": up.headers.get("content-type") || outCt })
        res.end(respBody)
      } else if (req.method === "POST" && path === "/v1/logs") {
        // Phoenix has no logs endpoint; accept and drop so opencode stays quiet.
        // An empty body is a valid (empty) ExportLogsServiceResponse.
        log(`${req.method} ${path} in=${body.length}B -> dropped (Phoenix has no logs endpoint)`)
        res.writeHead(200, { "content-type": "application/x-protobuf" })
        res.end(Buffer.alloc(0))
      } else {
        log(`404 ${req.method} ${path}`)
        res.writeHead(404)
        res.end("not found")
      }
    } catch (e) {
      log(`502 ${req.method} ${path}: ${e && e.message ? e.message : e}`)
      res.writeHead(502)
      res.end(String(e && e.message ? e.message : e))
    }
  })
})

server.listen(PORT, HOST, () => log(`otel-phoenix-proxy listening on ${HOST}:${PORT} -> ${UPSTREAM}/v1/traces`))