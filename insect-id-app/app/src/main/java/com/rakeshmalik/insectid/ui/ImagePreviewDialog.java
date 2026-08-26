package com.rakeshmalik.insectid.ui;

import android.app.Dialog;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.Drawable;
import android.util.DisplayMetrics;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.ImageView;

import com.google.android.material.card.MaterialCardView;
import com.rakeshmalik.insectid.R;

/**
 * Utility dialog to preview square images in a full-screen dismissible popup with side gaps.
 */
public class ImagePreviewDialog {

    /**
     * Shows the image preview dialog given a Bitmap.
     *
     * @param context the context to display the dialog in
     * @param bitmap the bitmap image to preview
     */
    public static void show(Context context, Bitmap bitmap) {
        if (context == null || bitmap == null) {
            return;
        }
        createAndShowDialog(context, imageView -> imageView.setImageBitmap(bitmap));
    }

    /**
     * Shows the image preview dialog given a Drawable.
     *
     * @param context the context to display the dialog in
     * @param drawable the drawable image to preview
     */
    public static void show(Context context, Drawable drawable) {
        if (context == null || drawable == null) {
            return;
        }
        createAndShowDialog(context, imageView -> imageView.setImageDrawable(drawable));
    }

    private interface ImageBinder {
        void bind(ImageView imageView);
    }

    private static void createAndShowDialog(Context context, ImageBinder binder) {
        View view = LayoutInflater.from(context).inflate(R.layout.dialog_image_preview, null);

        View rootLayout = view.findViewById(R.id.previewRootLayout);
        MaterialCardView cardView = view.findViewById(R.id.previewCardView);
        ImageView imageView = view.findViewById(R.id.previewImageView);

        binder.bind(imageView);

        // Calculate size to make the popup square and leave small gaps on 2 sides
        DisplayMetrics metrics = context.getResources().getDisplayMetrics();
        int minDimension = Math.min(metrics.widthPixels, metrics.heightPixels);
        int gap = (int) (20 * metrics.density); // 20dp margin on each side
        int squareSize = minDimension - (2 * gap);

        ViewGroup.LayoutParams params = cardView.getLayoutParams();
        if (params != null) {
            params.width = squareSize;
            params.height = squareSize;
            cardView.setLayoutParams(params);
        }

        Dialog dialog = new Dialog(context);
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE);
        dialog.setContentView(view);

        Window window = dialog.getWindow();
        if (window != null) {
            window.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            window.setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
            window.setDimAmount(0.65f);
        }

        dialog.setCanceledOnTouchOutside(true);
        dialog.setCancelable(true);

        // Close popup on clicking anywhere on screen
        rootLayout.setOnClickListener(v -> dialog.dismiss());
        cardView.setOnClickListener(v -> dialog.dismiss());
        imageView.setOnClickListener(v -> dialog.dismiss());

        dialog.show();
    }
}
