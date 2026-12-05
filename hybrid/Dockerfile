ARG BASE_IMAGE=vexdb-lite-course:pg18
FROM ${BASE_IMAGE}
COPY vexdb_pg/vexdb_lite.control vexdb_pg/sql/vexdb_lite--*.sql /tmp/vexdb-hybrid/
RUN install -m 644 /tmp/vexdb-hybrid/* "$(pg_config --sharedir)/extension/" \
    && rm -rf /tmp/vexdb-hybrid
