#! /usr/bin/env bash

# start_sqlite3_shell.sh
#
# Start SQLite3 shell
#

# check argument count
if [ $# -lt 1 ]; then
    echo "Usage: $0 <DB_file.db>" >&2
    exit 1
fi

DATABASE_NAME=$1

if [[ ! -f "$DATABASE_NAME" ]]; then
    echo "error: no such file: $DATABASE_NAME" >&2
    exit 1
fi

echo "Database name: $DATABASE_NAME"
sqlite3 "$DATABASE_NAME"

