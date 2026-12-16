# Security

Report security vulnerabilities in SenseLib privately, not in public issues, as the [security policy of Senseful I/O](https://github.com/senseful-io/.github/blob/main/SECURITY.md) describes.

## Untrusted files and plugins

- SenseLib reads files that may come from untrusted sources. Readers must not execute content from a file.
- The CSV writer writes text as it is. A spreadsheet program that opens such a file can take text that starts with =, +, - or @ for a formula. For spreadsheets, write an .xlsx file, in which the Excel writer stores text as text.
- Plugins are Python code. An installed plugin, or a file passed with `--plugin`, runs with the permissions of the process that runs SenseLib, as in any Python plugin system. SenseLib loads nothing by itself from the working directory.
