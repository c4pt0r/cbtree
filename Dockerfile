# cbtree-redis: the RESP2 server example as a container (Linux x86-64-v3: AVX2 + PCLMUL).
FROM debian:trixie-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY cbtree.c cbtree.h Makefile ./
COPY examples/redis_server.c examples/
RUN make server CFLAGS="-std=c11 -Wall -Wextra -Werror -O3 -march=x86-64-v3 -pthread -fPIC -D_POSIX_C_SOURCE=200809L -I."

FROM debian:trixie-slim
# redis-cli only, for health probes (`redis-cli ping`).
RUN apt-get update && apt-get install -y --no-install-recommends redis-tools && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 999 cbtree && useradd -u 999 -g 999 -M -s /usr/sbin/nologin cbtree \
    && mkdir /data && chown 999:999 /data
COPY --from=build /src/cbtree-redis /usr/local/bin/cbtree-redis
USER 999:999
VOLUME /data
EXPOSE 6379
ENTRYPOINT ["cbtree-redis", "--host", "0.0.0.0", "--port", "6379", "--db", "/data/cbtree.db"]
CMD ["--threads", "4"]
