const std = @import("std");
const raylib = @import("raylib");
const LinearRegression = @import("main.zig").LinearRegression;

const Self = @This();

const Point = LinearRegression.Point;
const Model = LinearRegression.Model;

extern fn rlDrawRenderBatchActive() void;

const Range = struct {
    min: f64,
    max: f64,

    fn including(self: Range, value: f64) Range {
        return .{ .min = @min(self.min, value), .max = @max(self.max, value) };
    }

    fn padded(self: Range) Range {
        var padding = (self.max - self.min) * 0.05;

        if (padding == 0) {
            padding = @max(1, @abs(self.min) * 0.05);
        }

        return .{ .min = self.min - padding, .max = self.max + padding };
    }

    fn project(self: Range, value: f64, start: f32, end: f32) f32 {
        std.debug.assert(self.max > self.min);

        const fraction: f32 = @floatCast((value - self.min) / (self.max - self.min));

        return start + (end - start) * fraction;
    }

    fn tickStep(self: Range) f64 {
        const smallest_step = (self.max - self.min) / 6;
        const magnitude = std.math.pow(f64, 10, @floor(@log10(smallest_step)));

        for ([_]f64{ 1, 2, 5 }) |multiple| {
            if (magnitude * multiple >= smallest_step) {
                return magnitude * multiple;
            }
        }

        return magnitude * 10;
    }
};

const Area = struct {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,

    fn current() Area {
        return .{
            .left = 150,
            .right = @floatFromInt(raylib.GetScreenWidth() - 40),
            .top = 60,
            .bottom = @floatFromInt(raylib.GetScreenHeight() - 170),
        };
    }
};

const font_size = 20;
const maximum_tick_count = 8;

const background_color: raylib.Color = .{ .r = 24, .g = 26, .b = 32, .a = 255 };
const grid_color: raylib.Color = .{ .r = 52, .g = 56, .b = 66, .a = 255 };
const text_color: raylib.Color = .{ .r = 220, .g = 224, .b = 232, .a = 255 };
const data_color: raylib.Color = .{ .r = 201, .g = 133, .b = 0, .a = 255 };
const trained_color: raylib.Color = .{ .r = 25, .g = 158, .b = 112, .a = 255 };
const reference_color: raylib.Color = .{ .r = 70, .g = 130, .b = 255, .a = 255 };

points: []const Point,
model: Model,
reference: Model,
mileage_range: Range,
price_range: Range,

fn init(points: []const Point, model: Model) !Self {
    std.debug.assert(points.len > 0);

    const reference = try LinearRegression.ordinaryLeastSquares(points);
    var mileage_range: Range = .{ .min = points[0].km, .max = points[0].km };
    var price_range: Range = .{ .min = points[0].price, .max = points[0].price };

    for (points) |point| {
        mileage_range = mileage_range.including(point.km);
        price_range = price_range.including(point.price);
    }

    for ([_]Model{ model, reference }) |line| {
        price_range = price_range.including(line.estimate(mileage_range.min));
        price_range = price_range.including(line.estimate(mileage_range.max));
    }

    return .{
        .points = points,
        .model = model,
        .reference = reference,
        .mileage_range = mileage_range.padded(),
        .price_range = price_range.padded(),
    };
}

pub fn run(points: []const Point, model: Model, maybe_output_path: ?[:0]const u8) !void {
    const self = try init(points, model);
    var flags: c_uint = raylib.FLAG_WINDOW_RESIZABLE | raylib.FLAG_WINDOW_HIGHDPI | raylib.FLAG_MSAA_4X_HINT;

    if (maybe_output_path != null) {
        flags |= raylib.FLAG_WINDOW_HIDDEN;
    }

    raylib.SetTraceLogLevel(raylib.LOG_WARNING);
    raylib.SetConfigFlags(flags);
    raylib.InitWindow(1200, 750, "ft_linear_regression");

    if (!raylib.IsWindowReady()) {
        return error.WindowUnavailable;
    }

    defer raylib.CloseWindow();

    if (maybe_output_path) |output_path| {
        return self.exportImage(output_path);
    }

    raylib.SetWindowMinSize(1150, 500);
    raylib.SetTargetFPS(60);

    // GetCharPressed follows the keyboard layout; KEY_Q is the physical key, which is "a" on AZERTY.
    while (!raylib.WindowShouldClose() and raylib.GetCharPressed() != 'q') {
        raylib.BeginDrawing();
        self.draw();
        raylib.EndDrawing();
    }
}

fn exportImage(self: Self, output_path: [:0]const u8) !void {
    raylib.BeginDrawing();
    self.draw();

    // The pixels must be read before EndDrawing swaps the buffers.
    rlDrawRenderBatchActive();

    const image = raylib.LoadImageFromScreen();
    defer raylib.UnloadImage(image);

    raylib.EndDrawing();

    if (!raylib.ExportImage(image, output_path.ptr)) {
        return error.ImageExportFailed;
    }
}

fn draw(self: Self) void {
    const area: Area = .current();

    raylib.ClearBackground(background_color);
    self.drawAxes(area);

    for (self.points) |point| {
        const center = self.position(area, point.km, point.price);

        raylib.DrawCircleV(center, 7, background_color);
        raylib.DrawCircleV(center, 5, data_color);
    }

    self.drawModel(area, self.reference, 5, reference_color);
    self.drawModel(area, self.model, 3, trained_color);

    self.drawLegend(@intFromFloat(area.bottom + 70));
}

fn position(self: Self, area: Area, mileage: f64, price: f64) raylib.Vector2 {
    return .{
        .x = self.price_range.project(price, area.left, area.right),
        .y = self.mileage_range.project(mileage, area.bottom, area.top),
    };
}

fn drawModel(self: Self, area: Area, model: Model, thickness: f32, color: raylib.Color) void {
    const start = self.position(area, self.mileage_range.min, model.estimate(self.mileage_range.min));
    const end = self.position(area, self.mileage_range.max, model.estimate(self.mileage_range.max));

    raylib.BeginScissorMode(
        @intFromFloat(area.left),
        @intFromFloat(area.top),
        @intFromFloat(@max(0, area.right - area.left)),
        @intFromFloat(@max(0, area.bottom - area.top)),
    );
    raylib.DrawLineEx(start, end, thickness, color);
    raylib.EndScissorMode();
}

fn drawAxes(self: Self, area: Area) void {
    const price_step = self.price_range.tickStep();
    const mileage_step = self.mileage_range.tickStep();

    for (0..maximum_tick_count) |index| {
        const offset: f64 = @floatFromInt(index);
        const price = (@ceil(self.price_range.min / price_step) + offset) * price_step;
        const mileage = (@ceil(self.mileage_range.min / mileage_step) + offset) * mileage_step;

        if (price <= self.price_range.max) {
            const x = self.price_range.project(price, area.left, area.right);
            const label = raylib.TextFormat("%.6g", price);
            const label_x = @as(c_int, @intFromFloat(x)) - @divTrunc(raylib.MeasureText(label, font_size), 2);

            raylib.DrawLineV(.{ .x = x, .y = area.top }, .{ .x = x, .y = area.bottom }, grid_color);
            raylib.DrawText(label, label_x, @intFromFloat(area.bottom + 10), font_size, text_color);
        }

        if (mileage <= self.mileage_range.max) {
            const y = self.mileage_range.project(mileage, area.bottom, area.top);
            const label = raylib.TextFormat("%.6g", mileage);
            const label_x = @as(c_int, @intFromFloat(area.left)) - 10 - raylib.MeasureText(label, font_size);

            raylib.DrawLineV(.{ .x = area.left, .y = y }, .{ .x = area.right, .y = y }, grid_color);
            raylib.DrawText(label, label_x, @intFromFloat(y - font_size / 2), font_size, text_color);
        }
    }

    const price_title = "price";
    const price_title_x = @as(c_int, @intFromFloat(area.right)) - raylib.MeasureText(price_title, font_size);

    raylib.DrawText("mileage (km)", 20, 20, font_size, text_color);
    raylib.DrawText(price_title, price_title_x, @intFromFloat(area.bottom + 36), font_size, text_color);
}

fn drawLegend(self: Self, top: c_int) void {
    raylib.DrawCircle(35, top + font_size / 2, 5, data_color);
    raylib.DrawText(raylib.TextFormat("data: %d cars", @as(c_int, @intCast(self.points.len))), 60, top, font_size, text_color);

    self.drawModelLegend(top + 30, "trained", self.model, trained_color);
    self.drawModelLegend(top + 60, "OLS reference", self.reference, reference_color);
}

fn drawModelLegend(self: Self, top: c_int, name: [*:0]const u8, model: Model, color: raylib.Color) void {
    const metrics = LinearRegression.metrics(self.points, model);
    const summary = raylib.TextFormat(
        "theta0 = %.5g   theta1 = %.4g   R2 = %.4g   MAE = %.4g   RMSE = %.4g",
        model.theta0,
        model.theta1,
        metrics.r2,
        metrics.mae,
        metrics.rmse,
    );

    raylib.DrawRectangle(25, top + font_size / 2 - 2, 22, 4, color);
    raylib.DrawText(name, 60, top, font_size, text_color);
    raylib.DrawText(summary, 230, top, font_size, text_color);
}

test "projection maps range ends to screen ends" {
    const range: Range = .{ .min = -10, .max = 10 };

    try std.testing.expectEqual(@as(f32, 100), range.project(-10, 100, 300));
    try std.testing.expectEqual(@as(f32, 200), range.project(0, 100, 300));
    try std.testing.expectEqual(@as(f32, 300), range.project(10, 100, 300));
}

test "padding always leaves a drawable range" {
    for ([_]f64{ 0, 7, -7, 1e150 }) |value| {
        const range = (Range{ .min = value, .max = value }).padded();

        try std.testing.expect(range.min < value and value < range.max);
    }
}

test "ticks are round and never exceed the tick budget" {
    try std.testing.expectEqual(@as(f64, 50000), (Range{ .min = 12000, .max = 250000 }).tickStep());
    try std.testing.expectEqual(@as(f64, 20), (Range{ .min = 0, .max = 110 }).tickStep());
    try std.testing.expectEqual(@as(f64, 100), (Range{ .min = 0, .max = 540 }).tickStep());

    for ([_]f64{ 1e-9, 0.3, 1, 6, 7.5, 59.9, 60, 61, 1e12 }) |span| {
        const range: Range = .{ .min = 0, .max = span };

        try std.testing.expect(span / range.tickStep() < maximum_tick_count);
    }
}

test "data and both lines stay inside the plot, price right and mileage up" {
    const points = [_]Point{ .{ .km = 0, .price = 10 }, .{ .km = 10, .price = 0 } };
    const plot = try init(&points, .{ .theta0 = 50, .theta1 = -10 });
    const area: Area = .{ .left = 0, .right = 100, .top = 0, .bottom = 100 };

    for ([_]Point{ points[0], points[1], .{ .km = 0, .price = 50 }, .{ .km = 10, .price = -50 } }) |point| {
        const center = plot.position(area, point.km, point.price);

        try std.testing.expect(center.x > 0 and center.x < 100 and center.y > 0 and center.y < 100);
    }

    const curved_points = [_]Point{ .{ .km = 0, .price = 0 }, .{ .km = 1, .price = 0 }, .{ .km = 2, .price = 10 } };
    const reference_below_data = try init(&curved_points, .{ .theta0 = 0, .theta1 = 0 });

    try std.testing.expect(reference_below_data.price_range.min < reference_below_data.reference.estimate(0));

    try std.testing.expect(plot.position(area, 0, 10).x > plot.position(area, 0, 0).x);
    try std.testing.expect(plot.position(area, 10, 0).y < plot.position(area, 0, 0).y);
}
