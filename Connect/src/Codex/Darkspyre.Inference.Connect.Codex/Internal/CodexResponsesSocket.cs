using System.Buffers;
using System.Net;
using System.Net.Http.Headers;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using Darkspyre.Inference.Common.LLM;

namespace Darkspyre.Inference.Connect.LLM.Internal;

/// <summary>Identifies one persistent-connection entry by endpoint, account and conversation (7.4). The key is what
/// stops one account or endpoint from finding another's socket or routing state.</summary>
internal readonly record struct CodexEntryKey(string Endpoint, string AccountId, string ConversationKey);

/// <summary>One adapter-owned connection entry: its socket, routing token, cooldown and in-flight state (7.4). Every
/// field is read and written only under the owning client's map lock; socket I/O happens outside it.</summary>
internal sealed class CodexEntry
{
    /// <summary>The open persistent connection, or null.</summary>
    internal CodexResponsesSocket? Socket;
    /// <summary>The access token the socket's handshake used.</summary>
    internal string? SocketAccessToken;
    /// <summary>The agent turn the routing token belongs to.</summary>
    internal Guid? TurnId;
    /// <summary>The x-codex-turn-state for that turn.</summary>
    internal string? TurnState;
    /// <summary>HTTP only until then, or null.</summary>
    internal DateTimeOffset? CooldownUntil;
    /// <summary>The one in-flight request on the socket, or null.</summary>
    internal object? Lease;
    /// <summary>Close the socket when its lease is released (credential fence).</summary>
    internal bool RetireSocket;
    /// <summary>Requests of any transport using this entry now.</summary>
    internal int InFlight;
    /// <summary>The last start or end of a request.</summary>
    internal DateTimeOffset LastUsed;
    /// <summary>The socket's handshake headers, until one response publishes them.</summary>
    internal IReadOnlyDictionary<string, IEnumerable<string>>? HandshakeUsage;
    /// <summary>When the handshake response arrived.</summary>
    internal DateTimeOffset HandshakeAt;
}

/// <summary>The terminal-event predicate the socket content shares with the client's SSE handling.</summary>
internal static class CodexStreamEvents
{
    internal static string? TerminalStatus(JsonElement root) => LlmJson.GetString(root, "type") switch
    {
        "response.completed" => "completed",
        "response.incomplete" => "incomplete",
        "response.failed" => "failed",
        "response.cancelled" => "cancelled",
        _ => null
    };

    internal static bool IsTerminal(JsonElement root) => TerminalStatus(root) is not null;
}

/// <summary>One persistent Responses WebSocket to the Codex backend. It negotiates permessage-deflate and carries one
/// <c>response.create</c> per request; server text messages are the same JSON events the SSE stream carries (7.5).</summary>
internal sealed class CodexResponsesSocket : IDisposable
{
    private readonly ClientWebSocket _socket;
    private readonly SemaphoreSlim _sendGate = new(1, 1);

    private CodexResponsesSocket(ClientWebSocket socket) => _socket = socket;

    /// <summary>The handshake response headers, fixed for the socket's life.</summary>
    internal IReadOnlyDictionary<string, IEnumerable<string>>? HandshakeHeaders { get; private set; }
    /// <summary>The socket's largest allowed client message, from x-codex-websocket-max-message-bytes, or null.</summary>
    internal long? MaxMessageBytes { get; private set; }
    /// <summary>The routing token the handshake carried, or null.</summary>
    internal string? HandshakeTurnState { get; private set; }

    internal static async Task<CodexResponsesSocket> ConnectAsync(
        Uri endpoint, HttpRequestHeaders requestHeaders, CancellationToken cancellationToken)
    {
        var socket = new ClientWebSocket();
        socket.Options.CollectHttpResponseDetails = true;
        socket.Options.DangerousDeflateOptions = new WebSocketDeflateOptions();
        foreach (KeyValuePair<string, IEnumerable<string>> header in requestHeaders)
        {
            if (string.Equals(header.Key, "OpenAI-Beta", StringComparison.OrdinalIgnoreCase)) { continue; }
            foreach (string value in header.Value) { socket.Options.SetRequestHeader(header.Key, value); }
        }
        socket.Options.SetRequestHeader("OpenAI-Beta", "responses_websockets=2026-02-06");
        try { await socket.ConnectAsync(endpoint, cancellationToken).ConfigureAwait(false); }
        catch { socket.Dispose(); throw; }
        var wrapper = new CodexResponsesSocket(socket) { HandshakeHeaders = socket.HttpResponseHeaders };
        wrapper.ReadHandshake();
        return wrapper;
    }

    private void ReadHandshake()
    {
        if (HandshakeHeaders is null) { return; }
        if (HandshakeHeaders.TryGetValue("x-codex-websocket-max-message-bytes", out IEnumerable<string>? max)
            && long.TryParse(max.FirstOrDefault(), out long bytes) && bytes > 0)
        {
            MaxMessageBytes = bytes;
        }
        if (HandshakeHeaders.TryGetValue("x-codex-turn-state", out IEnumerable<string>? state))
        {
            HandshakeTurnState = state.FirstOrDefault();
        }
    }

    internal async Task SendAsync(string message, CancellationToken cancellationToken)
    {
        await _sendGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await _socket.SendAsync(Encoding.UTF8.GetBytes(message), WebSocketMessageType.Text, true, cancellationToken)
                .ConfigureAwait(false);
        }
        finally { _sendGate.Release(); }
    }

    /// <summary>The next complete server text message, or null when the socket closed or failed.</summary>
    internal async Task<string?> ReceiveAsync(CancellationToken cancellationToken)
    {
        var writer = new ArrayBufferWriter<byte>();
        var segment = new byte[8192];
        while (true)
        {
            WebSocketReceiveResult result;
            try { result = await _socket.ReceiveAsync(segment, cancellationToken).ConfigureAwait(false); }
            catch (WebSocketException) { return null; }
            if (result.MessageType == WebSocketMessageType.Close) { return null; }
            writer.Write(segment.AsSpan(0, result.Count));
            if (result.EndOfMessage) { break; }
        }
        return Encoding.UTF8.GetString(writer.WrittenSpan);
    }

    internal void Close()
    {
        try { _socket.Abort(); } catch { /* the socket is being discarded */ }
        Dispose();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _socket.Dispose();
        _sendGate.Dispose();
    }
}

/// <summary>The response content of a request that took the socket. It writes the buffered first message and each later
/// server message as an SSE <c>data:</c> frame for the base's unchanged parser, captures the routing token from
/// <c>response.metadata</c> events, and owns the socket lease through terminal, cancellation, fault and disposal (7.5).</summary>
internal sealed class CodexSocketContent : HttpContent
{
    private readonly ICodexEntryOwner _owner;
    private readonly CodexEntryKey _key;
    private readonly CodexEntry _entry;
    private readonly CodexResponsesSocket _socket;
    private readonly Guid? _turnId;
    private readonly object _lease;
    private readonly string _first;
    private CodexSocketStream? _stream;

    internal CodexSocketContent(ICodexEntryOwner owner, CodexEntryKey key, CodexEntry entry,
        CodexResponsesSocket socket, Guid? turnId, object lease, string first)
    {
        _owner = owner;
        _key = key;
        _entry = entry;
        _socket = socket;
        _turnId = turnId;
        _lease = lease;
        _first = first;
    }

    private CodexSocketStream Stream() => _stream ??= new CodexSocketStream(_owner, _key, _entry, _socket, _turnId, _lease, _first);

    protected override Task<Stream> CreateContentReadStreamAsync() => Task.FromResult<Stream>(Stream());

    protected override Task<Stream> CreateContentReadStreamAsync(CancellationToken cancellationToken) =>
        Task.FromResult<Stream>(Stream());

    protected override async Task SerializeToStreamAsync(Stream stream, TransportContext? context) =>
        await Stream().CopyToAsync(stream).ConfigureAwait(false);

    protected override bool TryComputeLength(out long length) { length = 0; return false; }

    protected override void Dispose(bool disposing)
    {
        if (disposing) { Stream().Dispose(); }
        base.Dispose(disposing);
    }
}

/// <summary>Reads socket messages and yields them as SSE <c>data:</c> frames. Releases the lease once: on the terminal
/// event it keeps the socket; on disposal, cancellation or fault before terminal it closes the socket and clears the
/// entry's socket (7.5).</summary>
internal sealed class CodexSocketStream : Stream
{
    private readonly ICodexEntryOwner _owner;
    private readonly CodexEntryKey _key;
    private readonly CodexEntry _entry;
    private readonly CodexResponsesSocket _socket;
    private readonly Guid? _turnId;
    private readonly object _lease;
    private string? _pendingFirst;
    private byte[] _current = [];
    private int _position;
    private bool _endAfterCurrent;
    private bool _finished;
    private bool _released;

    internal CodexSocketStream(ICodexEntryOwner owner, CodexEntryKey key, CodexEntry entry,
        CodexResponsesSocket socket, Guid? turnId, object lease, string first)
    {
        _owner = owner;
        _key = key;
        _entry = entry;
        _socket = socket;
        _turnId = turnId;
        _lease = lease;
        _pendingFirst = first;
    }

    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override void Flush() { }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    public override int Read(byte[] buffer, int offset, int count) =>
        ReadAsync(buffer.AsMemory(offset, count), CancellationToken.None).AsTask().GetAwaiter().GetResult();

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        while (_position >= _current.Length)
        {
            if (_endAfterCurrent)
            {
                _endAfterCurrent = false;
                _finished = true;
                Release(closeSocket: false);
                return 0;
            }
            if (_finished) { return 0; }

            string? message;
            try { message = _pendingFirst is { } first ? TakeFirst(first) : await _socket.ReceiveAsync(cancellationToken).ConfigureAwait(false); }
            catch { _finished = true; Release(closeSocket: true); throw; }
            if (message is null) { _finished = true; Release(closeSocket: true); return 0; }

            Observe(message);
            _current = Encoding.UTF8.GetBytes("data: " + message + "\n\n");
            _position = 0;
        }
        int copied = Math.Min(buffer.Length, _current.Length - _position);
        _current.AsSpan(_position, copied).CopyTo(buffer.Span);
        _position += copied;
        return copied;
    }

    private string TakeFirst(string first) { _pendingFirst = null; return first; }

    private void Observe(string message)
    {
        try
        {
            using JsonDocument document = JsonDocument.Parse(message);
            JsonElement root = document.RootElement;
            if (LlmJson.GetString(root, "type") == "response.metadata"
                && root.TryGetProperty("headers", out JsonElement headers)
                && headers.ValueKind == JsonValueKind.Object
                && LlmJson.GetString(headers, "x-codex-turn-state") is { } routing)
            {
                _owner.CaptureTurnState(_key, _entry, _turnId, routing);
            }
            if (CodexStreamEvents.IsTerminal(root))
            {
                _endAfterCurrent = true;
                Release(closeSocket: false);
            }
        }
        catch (JsonException) { /* a non-JSON frame passes through unchanged for the base parser */ }
    }

    private void Release(bool closeSocket)
    {
        if (_released) { return; }
        _released = true;
        _owner.ReleaseLease(_entry, _lease, closeSocket);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && !_released) { Release(closeSocket: !_finished); }
        base.Dispose(disposing);
    }
}

/// <summary>Wraps the response content of a keyed request. It carries the handshake observation time for the one
/// response that took the socket's headers, and runs the logical request's end step once on disposal (7.4).</summary>
internal sealed class CodexRequestContent : HttpContent
{
    private readonly ICodexEntryOwner _owner;
    private readonly CodexEntry _entry;
    private readonly HttpContent _inner;
    private bool _ended;

    internal CodexRequestContent(ICodexEntryOwner owner, CodexEntry entry, HttpContent inner,
        DateTimeOffset? handshakeAt)
    {
        _owner = owner;
        _entry = entry;
        _inner = inner;
        HandshakeAt = handshakeAt;
    }

    /// <summary>The handshake response time, when this response took the socket's handshake headers; else null.</summary>
    internal DateTimeOffset? HandshakeAt { get; }

    protected override Task<Stream> CreateContentReadStreamAsync() => _inner.ReadAsStreamAsync();

    protected override Task<Stream> CreateContentReadStreamAsync(CancellationToken cancellationToken) =>
        _inner.ReadAsStreamAsync(cancellationToken);

    protected override Task SerializeToStreamAsync(Stream stream, TransportContext? context) => _inner.CopyToAsync(stream);

    protected override bool TryComputeLength(out long length) { length = 0; return false; }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            if (!_ended) { _ended = true; _owner.EndRequest(_entry); }
            _inner.Dispose();
        }
        base.Dispose(disposing);
    }
}

/// <summary>The lock-guarded entry operations the socket content calls back into: the client owns the map (7.4).</summary>
internal interface ICodexEntryOwner
{
    void CaptureTurnState(CodexEntryKey key, CodexEntry entry, Guid? turnId, string value);
    void ReleaseLease(CodexEntry entry, object lease, bool closeSocket);
    void EndRequest(CodexEntry entry);
}
