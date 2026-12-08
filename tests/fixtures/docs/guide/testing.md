# Testing

Use the `TestClient` to call your application in tests without starting a server.

## WebSockets {#websockets}

`TestClient.websocket_connect()` opens a WebSocket connection to an endpoint so you can send and receive
messages in a test.

## Overriding dependencies {#overrides}

Set `app.dependency_overrides[original] = replacement` to swap a dependency during tests, for example to
use a test database instead of the real one.
