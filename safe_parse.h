#ifndef SAFE_PARSE_H
#define SAFE_PARSE_H

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>

/**
 * Parse integer argument with validation.
 * Returns: parsed value (>0) on success, -1 on error.
 * Prints error to stderr on failure.
 */
static inline int safe_parse_int(const char *arg, int min_val, int max_val) {
    if (!arg || strlen(arg) == 0) {
        fprintf(stderr, "Error: argument is NULL or empty\n");
        return -1;
    }
    
    // Check for valid numeric string
    char *endptr;
    long val = strtol(arg, &endptr, 10);
    
    // Entire string must be consumed as a number
    if (*endptr != '\0') {
        fprintf(stderr, "Error: '%s' is not a valid integer\n", arg);
        return -1;
    }
    
    // Range check
    if (val < min_val || val > max_val) {
        fprintf(stderr, "Error: value %ld out of range [%d, %d]\n", val, min_val, max_val);
        return -1;
    }
    
    return (int)val;
}

#endif
