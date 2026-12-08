# Middleware

Middleware runs before every request and after every response.

## CORS {#cors}

Use `CORSMiddleware` to allow browsers on other origins to call your API. Pass `allow_origins` with the
list of allowed origins; use `["*"]` to allow any origin.

## Timing middleware {#timing}

A middleware can measure how long each request takes and add an `X-Process-Time` header to the response.
